// Renders the app icon: a hexagon of connected points around one pipe, on Apple system blue.
// Geometry matches src/trenchtwin/viewer/icon.svg (64-unit grid, y down).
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

// Maps the 64-unit design grid (y down) to the 1024 px canvas (y up).
func point(_ x: Double, _ y: Double) -> CGPoint {
    CGPoint(x: x * size / 64, y: (64 - y) * size / 64)
}

func render(dark: Bool, to name: String) throws {
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CGContext(
        data: nil, width: Int(size), height: Int(size), bitsPerComponent: 8, bytesPerRow: 0, space: space,
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!

    // Background: Apple system blue gradient (light) or black (dark).
    if dark {
        ctx.setFillColor(color(0x000000))
        ctx.fill(CGRect(x: 0, y: 0, width: size, height: size))
    } else {
        let gradient = CGGradient(
            colorsSpace: space, colors: [color(0x0091FF), color(0x1E6EF4)] as CFArray, locations: [0, 1])!
        ctx.drawLinearGradient(gradient, start: CGPoint(x: 0, y: size), end: CGPoint(x: 0, y: 0), options: [])
    }

    let glyph = dark ? color(0x0091FF) : color(0xFFFFFF)
    let hexagon = [
        point(32, 12), point(49.3, 22), point(49.3, 42), point(32, 52), point(14.7, 42), point(14.7, 22),
    ]

    ctx.setStrokeColor(glyph)
    ctx.setLineWidth(3.5 * size / 64)
    ctx.setLineJoin(.round)
    ctx.beginPath()
    ctx.addLines(between: hexagon)
    ctx.closePath()
    ctx.strokePath()

    ctx.setFillColor(glyph)
    let node = 3 * size / 64
    for p in hexagon {
        ctx.fillEllipse(in: CGRect(x: p.x - node, y: p.y - node, width: 2 * node, height: 2 * node))
    }

    // The pipe, at the centre of the hexagon.
    let c = point(32, 32)
    let pipe = 5.5 * size / 64
    ctx.setFillColor(color(0xFFCC00))
    ctx.fillEllipse(in: CGRect(x: c.x - pipe, y: c.y - pipe, width: 2 * pipe, height: 2 * pipe))

    let image = ctx.makeImage()!
    let rep = NSBitmapImageRep(cgImage: image)
    try rep.representation(using: .png, properties: [:])!.write(to: out.appendingPathComponent(name))
}

try render(dark: false, to: "AppIcon.png")
try render(dark: true, to: "AppIcon-Dark.png")
