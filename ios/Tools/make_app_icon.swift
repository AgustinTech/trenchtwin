// Renders the app icon: a trench cross-section cut into the ground with one pipe.
// Usage: swift ios/Tools/make_app_icon.swift ios/TrenchTwin/Assets.xcassets/AppIcon.appiconset
import AppKit
import CoreGraphics

let size = 1024.0
let out = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ".")

func color(_ hex: UInt32, _ alpha: CGFloat = 1) -> CGColor {
    CGColor(
        srgbRed: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
        blue: CGFloat(hex & 0xFF) / 255, alpha: alpha)
}

func render(dark: Bool, to name: String) throws {
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CGContext(
        data: nil, width: Int(size), height: Int(size), bitsPerComponent: 8, bytesPerRow: 0, space: space,
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    // Background: deep indigo to blue (light) or near-black (dark).
    let stops = dark ? [color(0x1C1C2E), color(0x0B0B12)] : [color(0x5E5CE6), color(0x2F2CA8)]
    let gradient = CGGradient(colorsSpace: space, colors: stops as CFArray, locations: [0, 1])!
    ctx.drawLinearGradient(gradient, start: CGPoint(x: 0, y: size), end: CGPoint(x: size, y: 0), options: [])

    // Ground line with the trench cut into it (y grows upwards in Core Graphics).
    let groundY = 640.0
    let top = (left: 292.0, right: 732.0)
    let bottom = (left: 352.0, right: 672.0, y: 300.0)
    let glyph = dark ? color(0x8E8CFF) : color(0xFFFFFF)
    ctx.setStrokeColor(glyph)
    ctx.setLineWidth(44)
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)
    ctx.beginPath()
    ctx.move(to: CGPoint(x: 150, y: groundY))
    ctx.addLine(to: CGPoint(x: top.left, y: groundY))
    ctx.addLine(to: CGPoint(x: bottom.left, y: bottom.y))
    ctx.addLine(to: CGPoint(x: bottom.right, y: bottom.y))
    ctx.addLine(to: CGPoint(x: top.right, y: groundY))
    ctx.addLine(to: CGPoint(x: 874, y: groundY))
    ctx.strokePath()

    // The pipe, resting near the floor.
    ctx.setFillColor(color(0xFF9F0A))
    ctx.fillEllipse(in: CGRect(x: 512 - 78, y: bottom.y + 34, width: 156, height: 156))

    // Scan line sweeping across the trench.
    ctx.setStrokeColor(dark ? color(0x8E8CFF, 0.45) : color(0xFFFFFF, 0.45))
    ctx.setLineWidth(14)
    ctx.setLineDash(phase: 0, lengths: [6, 30])
    ctx.move(to: CGPoint(x: 220, y: 780))
    ctx.addLine(to: CGPoint(x: 804, y: 780))
    ctx.strokePath()

    let image = ctx.makeImage()!
    let rep = NSBitmapImageRep(cgImage: image)
    try rep.representation(using: .png, properties: [:])!.write(to: out.appendingPathComponent(name))
}

try render(dark: false, to: "AppIcon.png")
try render(dark: true, to: "AppIcon-Dark.png")
