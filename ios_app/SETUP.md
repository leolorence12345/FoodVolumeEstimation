# iOS App Setup

## Create the Xcode project

1. Open Xcode → File → New → Project
2. Choose: iOS → App
3. Settings:
   - Product Name: FoodVolumeScanner
   - Interface: SwiftUI
   - Language: Swift
   - Uncheck: Include Tests
4. Save inside `ios_app/`

## Replace generated files

Delete the auto-generated `ContentView.swift`.
Copy these 3 files into the project:
- `FoodVolumeScanner/FoodVolumeApp.swift`
- `FoodVolumeScanner/ARVolumeManager.swift`
- `FoodVolumeScanner/ContentView.swift`

## Add camera permission

In Info.plist, add:
- Key: `NSCameraUsageDescription`
- Value: `This app uses the camera to scan food and estimate its volume.`

Or in the Target → Info tab, click + and add:
  "Privacy - Camera Usage Description"

## Add ARKit capability

Target → Signing & Capabilities → + Capability → ARKit
(This may already be included automatically.)

## Run on device

- Connect iPhone 12
- Select your device in the toolbar
- Press ▶ (Xcode will ask you to trust the developer on the phone)

## How to use

1. Open app, point at the **table** (not the food yet)
2. Wait for green dot + "Table detected ✓"
3. Place food on the table
4. Tap **Scan Food** and slowly circle the phone around the food for 4 seconds
5. Volume appears automatically

## Accuracy note

iPhone 12 has no LiDAR. We're using ARKit's sparse feature points.
Accuracy is rough (~30-50% error). Good enough to validate the concept.
Smooth/uniform foods (yogurt, soup) will have fewer feature points → worse accuracy.
Textured foods (salad, rice, pasta) will work much better.
