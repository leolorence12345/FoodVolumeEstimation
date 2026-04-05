import SwiftUI
import ARKit
import SceneKit

// MARK: - ARSCNView wrapper with tap-to-select and per-item wireframe

struct ARSceneView: UIViewRepresentable {
    let session: ARSession
    @ObservedObject var manager: ARVolumeManager

    func makeCoordinator() -> Coordinator {
        Coordinator(manager: manager)
    }

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView()
        view.session = session
        view.automaticallyUpdatesLighting = true
        view.delegate = context.coordinator
        view.debugOptions = []
        view.showsStatistics = false

        context.coordinator.scnView = view

        let tapGesture = UITapGestureRecognizer(
            target: context.coordinator,
            action: #selector(Coordinator.handleTap(_:)))
        view.addGestureRecognizer(tapGesture)

        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {
        // When reset, remove all food wireframe nodes
        if manager.foodItems.isEmpty {
            context.coordinator.removeAllFoodNodes(from: uiView.scene)
        }
    }

    class Coordinator: NSObject, ARSCNViewDelegate {
        let manager: ARVolumeManager
        weak var scnView: ARSCNView?

        init(manager: ARVolumeManager) {
            self.manager = manager
        }

        // MARK: - Tap handling

        @objc func handleTap(_ gesture: UITapGestureRecognizer) {
            guard manager.isSelecting else { return }
            guard let scnView = scnView else { return }

            let location = gesture.location(in: scnView)

            // Raycast onto the mesh / estimated plane
            if let query = scnView.raycastQuery(
                from: location,
                allowing: .estimatedPlane,
                alignment: .any
            ) {
                let results = scnView.session.raycast(query)
                if let firstResult = results.first {
                    let worldPos = SIMD3<Float>(
                        firstResult.worldTransform.columns.3.x,
                        firstResult.worldTransform.columns.3.y,
                        firstResult.worldTransform.columns.3.z)

                    let countBefore = manager.foodItems.count
                    manager.addFoodItem(at: worldPos)

                    // If an item was added, create its wireframe node
                    if manager.foodItems.count > countBefore,
                       let newItem = manager.foodItems.last {
                        addWireframeNode(for: newItem, to: scnView.scene)
                    }
                }
            }
        }

        // MARK: - ARSCNViewDelegate — mesh rendering during scan

        func renderer(_ renderer: SCNSceneRenderer, nodeFor anchor: ARAnchor) -> SCNNode? {
            guard anchor is ARMeshAnchor else { return nil }
            return SCNNode()
        }

        func renderer(_ renderer: SCNSceneRenderer, didUpdate node: SCNNode, for anchor: ARAnchor) {
            guard let meshAnchor = anchor as? ARMeshAnchor else { return }

            if manager.isScanning {
                // During scan: show full wireframe for visual feedback
                node.geometry = makeWireframeGeometry(from: meshAnchor.geometry, color: .cyan)
            } else {
                // After scan: hide full mesh — per-item wireframes are separate nodes
                node.geometry = nil
            }
        }

        // MARK: - Wireframe geometry builders

        private func makeWireframeGeometry(from meshGeometry: ARMeshGeometry, color: UIColor) -> SCNGeometry {
            let vertices = meshGeometry.vertices
            let faces = meshGeometry.faces

            let vertexSource = SCNGeometrySource(
                buffer: vertices.buffer,
                vertexFormat: vertices.format,
                semantic: .vertex,
                vertexCount: vertices.count,
                dataOffset: vertices.offset,
                dataStride: vertices.stride)

            let faceData = Data(
                bytesNoCopy: faces.buffer.contents(),
                count: faces.buffer.length,
                deallocator: .none)
            let element = SCNGeometryElement(
                data: faceData,
                primitiveType: .triangles,
                primitiveCount: faces.count,
                bytesPerIndex: faces.bytesPerIndex)

            let geometry = SCNGeometry(sources: [vertexSource], elements: [element])
            let material = SCNMaterial()
            material.fillMode = .lines
            material.diffuse.contents = color.withAlphaComponent(0.5)
            material.isDoubleSided = true
            geometry.materials = [material]
            return geometry
        }

        /// Creates a wireframe SCNNode from a food item's world-space triangles.
        func addWireframeNode(for item: FoodItem, to scene: SCNScene) {
            let triangles = item.triangleIndices.map { manager.allFoodTriangles[$0] }
            guard !triangles.isEmpty else { return }

            // Build vertex array (3 vertices per triangle, world space)
            var vertexData = Data()
            vertexData.reserveCapacity(triangles.count * 3 * MemoryLayout<SIMD3<Float>>.size)
            for tri in triangles {
                var v0 = tri.v0; var v1 = tri.v1; var v2 = tri.v2
                vertexData.append(Data(bytes: &v0, count: MemoryLayout<SIMD3<Float>>.size))
                vertexData.append(Data(bytes: &v1, count: MemoryLayout<SIMD3<Float>>.size))
                vertexData.append(Data(bytes: &v2, count: MemoryLayout<SIMD3<Float>>.size))
            }

            let vertexCount = triangles.count * 3
            let source = SCNGeometrySource(
                data: vertexData,
                semantic: .vertex,
                vectorCount: vertexCount,
                usesFloatComponents: true,
                componentsPerVector: 3,
                bytesPerComponent: MemoryLayout<Float>.size,
                dataOffset: 0,
                dataStride: MemoryLayout<SIMD3<Float>>.size)

            // Build index array (sequential: 0, 1, 2, 3, 4, 5, ...)
            var indices: [UInt32] = []
            indices.reserveCapacity(vertexCount)
            for i in 0..<UInt32(vertexCount) {
                indices.append(i)
            }
            let indexData = Data(bytes: indices, count: indices.count * MemoryLayout<UInt32>.size)
            let element = SCNGeometryElement(
                data: indexData,
                primitiveType: .triangles,
                primitiveCount: triangles.count,
                bytesPerIndex: MemoryLayout<UInt32>.size)

            let geometry = SCNGeometry(sources: [source], elements: [element])
            let material = SCNMaterial()
            material.fillMode = .lines
            material.diffuse.contents = item.color.withAlphaComponent(0.7)
            material.isDoubleSided = true
            geometry.materials = [material]

            let node = SCNNode(geometry: geometry)
            node.name = "foodItem_\(item.id.uuidString)"
            scene.rootNode.addChildNode(node)
        }

        /// Removes a specific food item's wireframe node.
        func removeFoodNode(id: UUID, from scene: SCNScene) {
            let name = "foodItem_\(id.uuidString)"
            scene.rootNode.childNode(withName: name, recursively: false)?.removeFromParentNode()
        }

        /// Removes all food wireframe nodes.
        func removeAllFoodNodes(from scene: SCNScene) {
            for node in scene.rootNode.childNodes where node.name?.hasPrefix("foodItem_") == true {
                node.removeFromParentNode()
            }
        }
    }
}

// MARK: - Main screen

struct ContentView: View {

    @StateObject private var manager = ARVolumeManager()

    var body: some View {
        ZStack {
            ARSceneView(session: manager.session, manager: manager)
                .ignoresSafeArea()

            VStack(spacing: 0) {

                // -- Top status bar
                statusBar

                // -- LiDAR warning
                if !manager.lidarSupported {
                    Text("No LiDAR sensor — volume accuracy will be reduced")
                        .font(.caption2)
                        .multilineTextAlignment(.center)
                        .padding(8)
                        .background(.red.opacity(0.7))
                        .foregroundColor(.white)
                        .cornerRadius(10)
                        .padding(.horizontal, 20)
                        .padding(.top, 8)
                }

                Spacer()

                // -- Per-item volume list (LiDAR mode)
                if !manager.foodItems.isEmpty {
                    foodItemsList
                        .padding(.bottom, 12)
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                }

                // -- Single volume card (non-LiDAR fallback)
                if let vol = manager.estimatedVolumeMl, !manager.lidarSupported {
                    volumeCard(vol)
                        .padding(.bottom, 16)
                        .transition(.scale.combined(with: .opacity))
                }

                // -- Counter while scanning
                if manager.isScanning {
                    Text(manager.lidarSupported
                         ? "\(manager.triangleCount) mesh faces captured"
                         : "\(manager.triangleCount) points captured")
                        .font(.caption)
                        .padding(6)
                        .background(.black.opacity(0.55))
                        .foregroundColor(.white)
                        .cornerRadius(8)
                        .padding(.bottom, 10)
                }

                // -- Action buttons
                actionButtons
                    .padding(.bottom, 48)
            }
        }
        .animation(.easeInOut(duration: 0.3), value: manager.foodItems.count)
        .animation(.easeInOut(duration: 0.3), value: manager.isSelecting)
    }

    // MARK: - Sub-views

    private var statusBar: some View {
        HStack {
            Circle()
                .fill(statusDotColor)
                .frame(width: 8, height: 8)
            Text(manager.statusMessage)
                .font(.subheadline)
                .foregroundColor(.white)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(.black.opacity(0.65))
        .cornerRadius(20)
        .padding(.top, 60)
    }

    private var statusDotColor: Color {
        if manager.isSelecting { return .yellow }
        if manager.planeDetected { return .green }
        return .orange
    }

    private var foodItemsList: some View {
        VStack(spacing: 6) {
            ForEach(manager.foodItems) { item in
                HStack(spacing: 10) {
                    Circle()
                        .fill(Color(item.color))
                        .frame(width: 12, height: 12)
                    Text(item.label)
                        .font(.subheadline)
                        .foregroundColor(.white)
                    Spacer()
                    if let vol = item.volumeMl {
                        Text(String(format: "%.0f ml", vol))
                            .font(.subheadline.bold())
                            .foregroundColor(.white)
                    }
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 4)
            }

            if manager.foodItems.count > 1, let total = manager.totalVolumeMl {
                Rectangle()
                    .fill(.white.opacity(0.2))
                    .frame(height: 1)
                    .padding(.horizontal, 16)

                HStack {
                    Text("Total")
                        .font(.headline)
                        .foregroundColor(.white)
                    Spacer()
                    Text(String(format: "%.0f ml (%.2f cups)", total, total / 240.0))
                        .font(.headline)
                        .foregroundColor(.white)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 4)
            }
        }
        .padding(.vertical, 14)
        .background(.black.opacity(0.72))
        .cornerRadius(20)
        .padding(.horizontal, 20)
    }

    private func volumeCard(_ vol: Double) -> some View {
        VStack(spacing: 4) {
            Text("Estimated Volume")
                .font(.caption)
                .foregroundColor(.white.opacity(0.75))

            Text(String(format: "%.0f ml", vol))
                .font(.system(size: 52, weight: .bold, design: .rounded))
                .foregroundColor(.white)

            Text(String(format: "(%.2f cups)", vol / 240.0))
                .font(.caption)
                .foregroundColor(.white.opacity(0.7))
        }
        .padding(.horizontal, 32)
        .padding(.vertical, 20)
        .background(.black.opacity(0.72))
        .cornerRadius(20)
    }

    private var actionButtons: some View {
        HStack(spacing: 16) {
            // Reset button — always available
            Button(action: { manager.reset() }) {
                Image(systemName: "arrow.counterclockwise")
                    .font(.title2)
                    .padding(14)
                    .background(.white.opacity(0.2))
                    .foregroundColor(.white)
                    .clipShape(Circle())
            }

            if manager.isSelecting {
                // Done button during selection mode
                Button(action: { manager.finishSelection() }) {
                    Label("Done", systemImage: "checkmark.circle.fill")
                        .font(.headline)
                        .padding(.horizontal, 28)
                        .padding(.vertical, 14)
                        .background(.green)
                        .foregroundColor(.white)
                        .cornerRadius(30)
                }
            } else if !manager.isScanning && manager.foodItems.isEmpty {
                // Scan button
                Button(action: { manager.toggleScan() }) {
                    Label(
                        manager.isScanning ? "Stop" : "Scan Food",
                        systemImage: manager.isScanning ? "stop.circle.fill" : "camera.viewfinder")
                        .font(.headline)
                        .padding(.horizontal, 28)
                        .padding(.vertical, 14)
                        .background(manager.planeDetected ? Color.blue : Color.gray)
                        .foregroundColor(.white)
                        .cornerRadius(30)
                }
                .disabled(!manager.planeDetected)
            } else if manager.isScanning {
                // Stop button during scan
                Button(action: { manager.toggleScan() }) {
                    Label("Stop", systemImage: "stop.circle.fill")
                        .font(.headline)
                        .padding(.horizontal, 28)
                        .padding(.vertical, 14)
                        .background(.red)
                        .foregroundColor(.white)
                        .cornerRadius(30)
                }
            }
        }
    }
}
