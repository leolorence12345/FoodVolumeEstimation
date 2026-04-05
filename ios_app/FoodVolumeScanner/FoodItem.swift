import UIKit
import simd

struct FoodItem: Identifiable {
    let id = UUID()
    var label: String
    var worldCenter: SIMD3<Float>
    var volumeMl: Double?
    var triangleCount: Int = 0
    var color: UIColor
    var triangleIndices: [Int] = []

    static let palette: [UIColor] = [
        .cyan, .systemGreen, .systemOrange, .systemPink,
        .systemYellow, .systemPurple, .systemRed, .systemTeal
    ]
}
