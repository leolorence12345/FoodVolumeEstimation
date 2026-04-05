import ARKit
import simd

class ARVolumeManager: NSObject, ObservableObject, ARSessionDelegate {

    let session = ARSession()

    @Published var statusMessage = "Point at the table"
    @Published var triangleCount: Int = 0
    @Published var isScanning = false
    @Published var planeDetected = false
    @Published var lidarSupported = true

    // Multi-item state
    @Published var foodItems: [FoodItem] = []
    @Published var isSelecting = false
    @Published var totalVolumeMl: Double? = nil

    // Non-LiDAR fallback
    @Published var estimatedVolumeMl: Double? = nil

    private var tablePlane: ARPlaneAnchor?
    private var scanTimer: Timer?

    // LiDAR mesh data
    private var collectedMeshAnchors: [UUID: ARMeshAnchor] = [:]

    // Pre-filtered food triangles (above table, not wall/floor/table classified)
    private(set) var allFoodTriangles: [ClassifiedTriangle] = []
    private var assignedIndices: Set<Int> = []

    // Non-LiDAR fallback
    private var accumulatedPoints: [SIMD3<Float>] = []
    private var frameCounter: Int = 0

    override init() {
        super.init()
        session.delegate = self
        startARSession()
    }

    func startARSession() {
        let config = ARWorldTrackingConfiguration()
        config.planeDetection = .horizontal

        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.meshWithClassification) {
            config.sceneReconstruction = .meshWithClassification
            lidarSupported = true
        } else if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            config.sceneReconstruction = .mesh
            lidarSupported = true
        } else {
            lidarSupported = false
            statusMessage = "No LiDAR — using feature points (lower accuracy)"
        }

        session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    func toggleScan() {
        isScanning ? stopScan() : startScan()
    }

    func reset() {
        collectedMeshAnchors.removeAll()
        accumulatedPoints.removeAll()
        allFoodTriangles.removeAll()
        assignedIndices.removeAll()
        foodItems.removeAll()
        estimatedVolumeMl = nil
        totalVolumeMl = nil
        triangleCount = 0
        tablePlane = nil
        planeDetected = false
        isSelecting = false
        statusMessage = lidarSupported ? "Point at the table" : "No LiDAR — using feature points (lower accuracy)"
        startARSession()
    }

    private func startScan() {
        guard tablePlane != nil else {
            statusMessage = "Detecting table... wait a moment"
            return
        }
        collectedMeshAnchors.removeAll()
        accumulatedPoints.removeAll()
        allFoodTriangles.removeAll()
        assignedIndices.removeAll()
        foodItems.removeAll()
        estimatedVolumeMl = nil
        totalVolumeMl = nil
        triangleCount = 0
        frameCounter = 0
        isSelecting = false
        isScanning = true
        statusMessage = "Scanning — slowly circle the food (4 sec)"

        scanTimer = Timer.scheduledTimer(withTimeInterval: 4.0, repeats: false) { [weak self] _ in
            self?.stopScan()
        }
    }

    private func stopScan() {
        scanTimer?.invalidate()
        scanTimer = nil
        isScanning = false
        if lidarSupported {
            prepareTrianglesForSelection()
        } else {
            calculatePointVolume()
        }
    }

    // MARK: - ARSessionDelegate

    func session(_ session: ARSession, didAdd anchors: [ARAnchor]) {
        for anchor in anchors {
            if let plane = anchor as? ARPlaneAnchor, plane.alignment == .horizontal {
                updateBestPlane(plane)
            } else if let mesh = anchor as? ARMeshAnchor, isScanning, lidarSupported {
                collectedMeshAnchors[mesh.identifier] = mesh
                updateMeshCount()
            }
        }
    }

    func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) {
        for anchor in anchors {
            if let plane = anchor as? ARPlaneAnchor, plane.alignment == .horizontal {
                updateBestPlane(plane)
            } else if let mesh = anchor as? ARMeshAnchor, lidarSupported {
                collectedMeshAnchors[mesh.identifier] = mesh
                if isScanning { updateMeshCount() }
            }
        }
    }

    // Non-LiDAR fallback: feature-point collection
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard !lidarSupported, isScanning, let plane = tablePlane else { return }
        guard let rawPoints = frame.rawFeaturePoints else { return }

        frameCounter += 1
        guard frameCounter % 3 == 0 else { return }

        let (normal, origin) = planeGeometry(plane)
        var newPoints: [SIMD3<Float>] = []
        for point in rawPoints.points {
            let h = dot(point - origin, normal)
            if h > 0.005 && h < 0.30 {
                newPoints.append(point)
            }
        }
        accumulatedPoints.append(contentsOf: newPoints)
        let count = accumulatedPoints.count
        DispatchQueue.main.async { [weak self] in
            self?.triangleCount = count
        }
    }

    // MARK: - Helpers

    private func updateBestPlane(_ plane: ARPlaneAnchor) {
        let area = plane.planeExtent.width * plane.planeExtent.height
        let currentArea = tablePlane.map {
            $0.planeExtent.width * $0.planeExtent.height
        } ?? 0

        if area > currentArea {
            tablePlane = plane
            DispatchQueue.main.async {
                self.planeDetected = true
                if !self.isScanning && !self.isSelecting {
                    self.statusMessage = "Table detected ✓  Place food on it, then tap Scan"
                }
            }
        }
    }

    private func updateMeshCount() {
        var total = 0
        for (_, mesh) in collectedMeshAnchors {
            total += mesh.geometry.faces.count
        }
        let count = total
        DispatchQueue.main.async { [weak self] in
            self?.triangleCount = count
        }
    }

    func planeGeometry(_ plane: ARPlaneAnchor) -> (SIMD3<Float>, SIMD3<Float>) {
        let t = plane.transform
        var normal = SIMD3<Float>(t.columns.1.x, t.columns.1.y, t.columns.1.z)
        let origin = SIMD3<Float>(t.columns.3.x, t.columns.3.y, t.columns.3.z)
        if normal.y < 0 { normal = -normal }
        return (normalize(normal), origin)
    }

    func planeBasis(_ normal: SIMD3<Float>) -> (SIMD3<Float>, SIMD3<Float>) {
        var e1 = SIMD3<Float>(1, 0, 0)
        if abs(dot(e1, normal)) > 0.9 { e1 = SIMD3<Float>(0, 0, 1) }
        e1 = normalize(cross(normal, e1))
        let e2 = normalize(cross(normal, e1))
        return (e1, e2)
    }

    // MARK: - Classified triangle extraction

    struct ClassifiedTriangle {
        let v0: SIMD3<Float>
        let v1: SIMD3<Float>
        let v2: SIMD3<Float>
        let classification: ARMeshClassification
    }

    private func classifiedWorldSpaceTriangles(from meshAnchor: ARMeshAnchor) -> [ClassifiedTriangle] {
        let geometry = meshAnchor.geometry
        let vertices = geometry.vertices
        let faces = geometry.faces
        let anchorTransform = meshAnchor.transform

        var worldVertices: [SIMD3<Float>] = []
        worldVertices.reserveCapacity(vertices.count)

        for i in 0..<vertices.count {
            let ptr = vertices.buffer.contents()
                .advanced(by: vertices.offset + vertices.stride * i)
            let localPos = ptr.assumingMemoryBound(to: SIMD3<Float>.self).pointee
            let local4 = SIMD4<Float>(localPos.x, localPos.y, localPos.z, 1.0)
            let world4 = anchorTransform * local4
            worldVertices.append(SIMD3<Float>(world4.x, world4.y, world4.z))
        }

        var triangles: [ClassifiedTriangle] = []
        triangles.reserveCapacity(faces.count)
        let facesPtr = faces.buffer.contents()
        let indicesPerFace = faces.indexCountPerPrimitive
        let classificationSource = geometry.classification

        for f in 0..<faces.count {
            let base = f * indicesPerFace * MemoryLayout<UInt32>.size
            let i0 = Int(facesPtr.advanced(by: base)
                .assumingMemoryBound(to: UInt32.self).pointee)
            let i1 = Int(facesPtr.advanced(by: base + MemoryLayout<UInt32>.size)
                .assumingMemoryBound(to: UInt32.self).pointee)
            let i2 = Int(facesPtr.advanced(by: base + 2 * MemoryLayout<UInt32>.size)
                .assumingMemoryBound(to: UInt32.self).pointee)

            var meshClass: ARMeshClassification = .none
            if let cs = classificationSource {
                let classPtr = cs.buffer.contents()
                    .advanced(by: cs.offset + cs.stride * f)
                let rawValue = Int(classPtr.assumingMemoryBound(to: UInt8.self).pointee)
                meshClass = ARMeshClassification(rawValue: rawValue) ?? .none
            }

            triangles.append(ClassifiedTriangle(
                v0: worldVertices[i0],
                v1: worldVertices[i1],
                v2: worldVertices[i2],
                classification: meshClass))
        }
        return triangles
    }

    // MARK: - Selection mode

    private func prepareTrianglesForSelection() {
        guard let plane = tablePlane else {
            statusMessage = "No table plane — try again"
            return
        }
        guard !collectedMeshAnchors.isEmpty else {
            statusMessage = "No mesh data — scan more slowly"
            return
        }

        statusMessage = "Processing mesh…"
        let anchors = Array(collectedMeshAnchors.values)

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }

            let (normal, origin) = self.planeGeometry(plane)

            var allTriangles: [ClassifiedTriangle] = []
            for anchor in anchors {
                allTriangles.append(contentsOf: self.classifiedWorldSpaceTriangles(from: anchor))
            }

            // Filter: above table (3mm-30cm), not structural surfaces
            let foodTriangles = allTriangles.filter { tri in
                // Exclude known structural classifications
                switch tri.classification {
                case .wall, .floor, .ceiling, .table, .seat, .door, .window:
                    return false
                default:
                    break
                }

                let h0 = dot(tri.v0 - origin, normal)
                let h1 = dot(tri.v1 - origin, normal)
                let h2 = dot(tri.v2 - origin, normal)
                let maxH = max(h0, h1, h2)
                let minH = min(h0, h1, h2)
                // At least one vertex clearly above table, none too far below, max within food range
                return maxH > 0.003 && minH > -0.005 && maxH < 0.30
            }

            DispatchQueue.main.async {
                self.allFoodTriangles = foodTriangles
                self.assignedIndices.removeAll()
                self.triangleCount = foodTriangles.count

                if foodTriangles.isEmpty {
                    self.statusMessage = "No food mesh detected above table — try scanning closer"
                } else {
                    self.isSelecting = true
                    self.statusMessage = "Tap on each food item to measure it"
                }
            }
        }
    }

    // MARK: - Per-item selection

    func addFoodItem(at worldPosition: SIMD3<Float>) {
        guard let plane = tablePlane else { return }

        let (normal, origin) = planeGeometry(plane)
        let (e1, e2) = planeBasis(normal)

        let rel = worldPosition - origin
        let tapU = dot(rel, e1)
        let tapV = dot(rel, e2)

        // Find unassigned triangles within 10cm radius of tap
        let cropRadius: Float = 0.10
        let cropRadiusSq = cropRadius * cropRadius

        var itemTriangleIndices: [Int] = []
        for (index, tri) in allFoodTriangles.enumerated() {
            guard !assignedIndices.contains(index) else { continue }

            let centroid = (tri.v0 + tri.v1 + tri.v2) / 3.0
            let cRel = centroid - origin
            let du = dot(cRel, e1) - tapU
            let dv = dot(cRel, e2) - tapV
            if (du * du + dv * dv) < cropRadiusSq {
                itemTriangleIndices.append(index)
            }
        }

        guard itemTriangleIndices.count >= 4 else {
            statusMessage = "Not enough mesh here — try tapping closer to the food"
            return
        }

        for idx in itemTriangleIndices {
            assignedIndices.insert(idx)
        }

        let trianglesForVolume = itemTriangleIndices.map { idx -> SimpleTriangle in
            let ct = allFoodTriangles[idx]
            return SimpleTriangle(v0: ct.v0, v1: ct.v1, v2: ct.v2)
        }

        let volumeM3 = abs(computeClosedVolume(
            triangles: trianglesForVolume,
            planeNormal: normal,
            planeOrigin: origin))
        let volumeMl = Double(volumeM3) * 1_000_000.0

        let itemIndex = foodItems.count
        let color = FoodItem.palette[itemIndex % FoodItem.palette.count]

        var item = FoodItem(
            label: "Item \(itemIndex + 1)",
            worldCenter: worldPosition,
            color: color)
        item.volumeMl = volumeMl
        item.triangleCount = itemTriangleIndices.count
        item.triangleIndices = itemTriangleIndices

        foodItems.append(item)
        totalVolumeMl = foodItems.compactMap(\.volumeMl).reduce(0, +)
        statusMessage = "\(foodItems.count) item(s) selected — tap more or press Done"
    }

    func removeItem(id: UUID) {
        guard let index = foodItems.firstIndex(where: { $0.id == id }) else { return }
        let item = foodItems[index]
        for idx in item.triangleIndices {
            assignedIndices.remove(idx)
        }
        foodItems.remove(at: index)
        totalVolumeMl = foodItems.isEmpty ? nil : foodItems.compactMap(\.volumeMl).reduce(0, +)
        statusMessage = foodItems.isEmpty
            ? "Tap on each food item to measure it"
            : "\(foodItems.count) item(s) selected — tap more or press Done"
    }

    func finishSelection() {
        isSelecting = false
        if let total = totalVolumeMl {
            statusMessage = String(format: "Total: %.0f ml (%.2f cups)", total, total / 240.0)
        }
    }

    // MARK: - Volume computation

    private struct SimpleTriangle {
        let v0: SIMD3<Float>
        let v1: SIMD3<Float>
        let v2: SIMD3<Float>
    }

    private func computeClosedVolume(
        triangles: [SimpleTriangle],
        planeNormal: SIMD3<Float>,
        planeOrigin: SIMD3<Float>
    ) -> Float {
        var totalVolume: Float = 0.0
        let ref = planeOrigin

        for tri in triangles {
            // Top surface
            let a0 = tri.v0 - ref, a1 = tri.v1 - ref, a2 = tri.v2 - ref
            totalVolume += dot(a0, cross(a1, a2)) / 6.0

            // Bottom surface (projected onto table)
            let p0 = tri.v0 - dot(tri.v0 - planeOrigin, planeNormal) * planeNormal
            let p1 = tri.v1 - dot(tri.v1 - planeOrigin, planeNormal) * planeNormal
            let p2 = tri.v2 - dot(tri.v2 - planeOrigin, planeNormal) * planeNormal
            let b0 = p0 - ref, b1 = p1 - ref, b2 = p2 - ref
            totalVolume -= dot(b0, cross(b1, b2)) / 6.0

            // Side faces
            totalVolume += sideVolume(tri.v0, tri.v1, p1, p0, ref)
            totalVolume += sideVolume(tri.v1, tri.v2, p2, p1, ref)
            totalVolume += sideVolume(tri.v2, tri.v0, p0, p2, ref)
        }
        return totalVolume
    }

    private func sideVolume(
        _ t0: SIMD3<Float>, _ t1: SIMD3<Float>,
        _ b1: SIMD3<Float>, _ b0: SIMD3<Float>,
        _ ref: SIMD3<Float>
    ) -> Float {
        let a = t0 - ref, b = t1 - ref, c = b1 - ref, d = b0 - ref
        return dot(a, cross(b, c)) / 6.0 + dot(a, cross(c, d)) / 6.0
    }

    // MARK: - Fallback: feature-point volume (non-LiDAR)

    private func calculatePointVolume() {
        guard let plane = tablePlane else {
            statusMessage = "No table plane — try again"
            return
        }
        guard accumulatedPoints.count >= 10 else {
            statusMessage = "Only \(accumulatedPoints.count) points — scan more slowly"
            return
        }

        statusMessage = "Calculating…"

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }

            let (normal, origin) = self.planeGeometry(plane)
            let (e1, e2) = self.planeBasis(normal)

            var cells: [(u: Float, v: Float, h: Float)] = []
            for pt in self.accumulatedPoints {
                let rel = pt - origin
                let h = dot(rel, normal)
                if h > 0.005 && h < 0.30 {
                    cells.append((dot(rel, e1), dot(rel, e2), h))
                }
            }

            guard cells.count >= 10 else {
                DispatchQueue.main.async {
                    self.statusMessage = "Too few points above table (\(cells.count))"
                }
                return
            }

            let cellSize: Float = 0.01
            let uMin = cells.map(\.u).min()!
            let vMin = cells.map(\.v).min()!
            let uMax = cells.map(\.u).max()!
            let vMax = cells.map(\.v).max()!

            let cols = max(1, Int((uMax - uMin) / cellSize) + 1)
            let rows = max(1, Int((vMax - vMin) / cellSize) + 1)

            var heightSum = [Float](repeating: 0, count: cols * rows)
            var heightCount = [Int](repeating: 0, count: cols * rows)

            for p in cells {
                let c = min(cols - 1, Int((p.u - uMin) / cellSize))
                let r = min(rows - 1, Int((p.v - vMin) / cellSize))
                let idx = r * cols + c
                heightSum[idx] += p.h
                heightCount[idx] += 1
            }

            var volumeM3: Float = 0
            let cellArea = cellSize * cellSize
            for idx in 0..<heightSum.count {
                guard heightCount[idx] > 0 else { continue }
                volumeM3 += (heightSum[idx] / Float(heightCount[idx])) * cellArea
            }

            let volumeMl = Double(volumeM3) * 1_000_000.0
            let count = cells.count

            DispatchQueue.main.async {
                self.estimatedVolumeMl = volumeMl
                self.triangleCount = count
                self.statusMessage = "\(count) points used"
            }
        }
    }
}
