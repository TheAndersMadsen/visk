#!/usr/bin/env swift
//
// make_visk_icon.swift
// Generates the flagship macOS AppIcon.icns and visual preview contact sheet for Visk.
//
// Aesthetic: Dieter Rams / Teenage Engineering / Braun minimalism — Matte Obsidian
// precision-milled chassis with recessed micro-bezel, faint half-pitch dot-matrix
// acoustic substrate, and a symmetrical 9x9 circular LED dot matrix illuminating
// an Amber (#FFB02E) -> Warm Coral (#FF5E45) V-pulse soundwave with physical radial
// bloom halos and bright specular hot-center cores.
//
// Zero external dependencies: uses native macOS CoreGraphics, CoreText, ImageIO,
// UniformTypeIdentifiers, and SwiftUI's native continuous superellipse geometry.
//

import Foundation
import CoreGraphics
import CoreText
import ImageIO
import UniformTypeIdentifiers
import SwiftUI

// MARK: - LED Matrix Specification

struct LEDCell {
    let col: Int
    let row: Int
    let intensity: CGFloat // 0.0 = unlit recessed micro-well (#22242A), >0 = lit LED
    let colorT: CGFloat    // 0.0 = Amber (#FFB02E), 1.0 = Warm Coral (#FF5E45)
}

/// Symmetrical 9x9 circular LED dot matrix with unbroken dark recessed perimeter
/// (row 0, row 8, col 0, col 8 = 0.0) framing 7 sculpted 3-dot vertical acoustic
/// soundwave columns arranged in a crisp, unmistakable V-wave silhouette.
func buildViskMatrix() -> (cols: Int, rows: Int, cells: [LEDCell]) {
    let grid: [[CGFloat]] = [
        // c0    c1    c2    c3    c4    c5    c6    c7    c8
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00], // r0: unlit perimeter
        [0.00, 0.98, 0.00, 0.00, 0.00, 0.00, 0.00, 0.98, 0.00], // r1: amber V wing crests
        [0.00, 1.00, 0.94, 0.00, 0.00, 0.00, 0.94, 1.00, 0.00], // r2: amber upper arms
        [0.00, 0.84, 1.00, 0.00, 0.00, 0.00, 1.00, 0.84, 0.00], // r3: golden-amber wave body
        [0.00, 0.00, 0.88, 0.96, 0.00, 0.96, 0.88, 0.00, 0.00], // r4: warm tangerine convergence
        [0.00, 0.00, 0.00, 1.00, 0.96, 1.00, 0.00, 0.00, 0.00], // r5: coral-tangerine core
        [0.00, 0.00, 0.00, 0.86, 1.00, 0.86, 0.00, 0.00, 0.00], // r6: warm coral throat
        [0.00, 0.00, 0.00, 0.00, 1.00, 0.00, 0.00, 0.00, 0.00], // r7: radiant coral apex
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00], // r8: unlit perimeter
    ]

    var cells: [LEDCell] = []
    cells.reserveCapacity(81)
    for r in 0..<9 {
        for c in 0..<9 {
            let colorT = max(0.0, min(1.0, CGFloat(r - 1) / 6.0))
            cells.append(LEDCell(col: c, row: r, intensity: grid[r][c], colorT: colorT))
        }
    }
    return (9, 9, cells)
}

// MARK: - Math & Color Utilities

@inline(__always)
func lerp(_ a: CGFloat, _ b: CGFloat, _ t: CGFloat) -> CGFloat {
    a + (b - a) * max(0.0, min(1.0, t))
}

/// Continuous Apple HIG macOS squircle path (G2-continuous superellipse corners).
func continuousSquirclePath(in rect: CGRect, cornerRatio: CGFloat = 0.225) -> CGPath {
    let radius = min(rect.width, rect.height) * cornerRatio
    return RoundedRectangle(cornerRadius: radius, style: .continuous).path(in: rect).cgPath
}

/// Radiant Amber (#FFB02E) -> Tangerine (#FF8738) -> Warm Coral (#FF5E45).
func ledRGB(for t: CGFloat) -> (CGFloat, CGFloat, CGFloat) {
    let c = max(0.0, min(1.0, t))
    if c < 0.5 {
        let u = c * 2.0
        return (
            1.000,
            lerp(0.690, 0.529, u), // #FFB02E -> #FF8738
            lerp(0.180, 0.220, u)
        )
    } else {
        let u = (c - 0.5) * 2.0
        return (
            1.000,
            lerp(0.529, 0.369, u), // #FF8738 -> #FF5E45
            lerp(0.220, 0.271, u)
        )
    }
}

func rgba(_ cs: CGColorSpace, _ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat) -> CGColor {
    CGColor(colorSpace: cs, components: [r, g, b, a])!
}

// MARK: - Icon Renderer (Native Resolution + Optical Sizing)

func renderViskIcon(pixelSize: Int) -> CGImage {
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    guard let ctx = CGContext(
        data: nil,
        width: pixelSize,
        height: pixelSize,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else {
        fatalError("Failed to create CGContext for size \(pixelSize)")
    }

    ctx.interpolationQuality = .high
    ctx.setAllowsAntialiasing(true)
    ctx.setShouldAntialias(true)

    let S = CGFloat(pixelSize)
    let scale = S / 1024.0

    // Optical sizing boost for small Dock / Menu Bar / Finder List resolutions
    let smallBoost: CGFloat
    if pixelSize <= 16 {
        smallBoost = 1.35
    } else if pixelSize <= 32 {
        smallBoost = 0.82
    } else if pixelSize <= 64 {
        smallBoost = 0.34
    } else {
        smallBoost = 0.0
    }

    // Top-down logical 1024x1024 design space
    ctx.translateBy(x: 0, y: S)
    ctx.scaleBy(x: scale, y: -scale)

    // Standard macOS HIG icon geometry: 100px inset on every side -> 824x824 continuous squircle
    let iconRect = CGRect(x: 100, y: 100, width: 824, height: 824)
    let squircle = continuousSquirclePath(in: iconRect, cornerRatio: 0.225)

    // 1. Grounded dual-layer macOS ambient + directional shadow (zero clipping inside 100px margin)
    if pixelSize >= 32 {
        ctx.saveGState()
        ctx.setShadow(
            offset: CGSize(width: 0, height: -18.0 * scale),
            blur: 28.0 * scale,
            color: rgba(cs, 0, 0, 0, 0.44)
        )
        ctx.addPath(squircle)
        ctx.setFillColor(rgba(cs, 0.055, 0.059, 0.071, 1.0))
        ctx.fillPath()
        ctx.restoreGState()

        ctx.saveGState()
        ctx.setShadow(
            offset: CGSize(width: 0, height: -4.0 * scale),
            blur: 8.0 * scale,
            color: rgba(cs, 0, 0, 0, 0.28)
        )
        ctx.addPath(squircle)
        ctx.setFillColor(rgba(cs, 0.055, 0.059, 0.071, 1.0))
        ctx.fillPath()
        ctx.restoreGState()
    } else {
        // Tight shadow at 16x16 so it never clips at the 1.56px outer margin
        ctx.saveGState()
        ctx.setShadow(
            offset: CGSize(width: 0, height: -0.5),
            blur: 0.85,
            color: rgba(cs, 0, 0, 0, 0.36)
        )
        ctx.addPath(squircle)
        ctx.setFillColor(rgba(cs, 0.055, 0.059, 0.071, 1.0))
        ctx.fillPath()
        ctx.restoreGState()
    }

    // 2. Clip inside outer continuous squircle
    ctx.saveGState()
    ctx.addPath(squircle)
    ctx.clip()

    // Deep Matte Obsidian outer body gradient (#1B1C20 top -> #0E0F12 bottom)
    let chassisGrad = CGGradient(
        colorSpace: cs,
        colorComponents: [
            0.125, 0.131, 0.149, 1.0, // subtle top studio light catch (#202126)
            0.106, 0.110, 0.125, 1.0, // #1B1C20
            0.072, 0.076, 0.088, 1.0,
            0.055, 0.059, 0.071, 1.0  // #0E0F12
        ],
        locations: [0.0, 0.18, 0.65, 1.0],
        count: 4
    )!
    ctx.drawLinearGradient(
        chassisGrad,
        start: CGPoint(x: 512, y: 100),
        end: CGPoint(x: 512, y: 924),
        options: []
    )

    // Soft overhead studio diffuse sheen on satin-blasted obsidian
    let sheenGrad = CGGradient(
        colorSpace: cs,
        colorComponents: [
            1.0, 1.0, 1.0, 0.060,
            1.0, 1.0, 1.0, 0.016,
            1.0, 1.0, 1.0, 0.000
        ],
        locations: [0.0, 0.45, 1.0],
        count: 3
    )!
    ctx.drawRadialGradient(
        sheenGrad,
        startCenter: CGPoint(x: 512, y: 115),
        startRadius: 0,
        endCenter: CGPoint(x: 512, y: 230),
        endRadius: 560,
        options: []
    )

    // Subtle recessed micro-bezel acoustic display panel (18px anodized rim)
    let wellRect = iconRect.insetBy(dx: 18, dy: 18)
    let wellPath = continuousSquirclePath(in: wellRect, cornerRatio: 0.222)

    let (cols, rows, cells) = buildViskMatrix()
    let matrixSpan: CGFloat = 576.0
    let pitch = matrixSpan / CGFloat(cols - 1) // 72.0px
    let totalW = pitch * CGFloat(cols - 1)
    let totalH = pitch * CGFloat(rows - 1)
    let yOpticalShift: CGFloat = -4.0
    let startX = 512.0 - totalW / 2.0
    let startY = 512.0 - totalH / 2.0 + yOpticalShift
    let wellRadius: CGFloat = pitch * 0.312
    let litRadius: CGFloat = pitch * (0.318 + smallBoost * 0.072)

    ctx.saveGState()
    ctx.addPath(wellPath)
    ctx.clip()

    // Velvet-matte inner recessed obsidian panel gradient
    let panelGrad = CGGradient(
        colorSpace: cs,
        colorComponents: [
            0.098, 0.103, 0.120, 1.0,
            0.068, 0.072, 0.084, 1.0,
            0.048, 0.051, 0.062, 1.0
        ],
        locations: [0.0, 0.48, 1.0],
        count: 3
    )!
    ctx.drawLinearGradient(
        panelGrad,
        start: CGPoint(x: 512, y: wellRect.minY),
        end: CGPoint(x: 512, y: wellRect.maxY),
        options: []
    )

    // Delicate perimeter vignette for tactile acoustic depth
    let vignetteGrad = CGGradient(
        colorSpace: cs,
        colorComponents: [0, 0, 0, 0.0, 0, 0, 0, 0.0, 0, 0, 0, 0.25],
        locations: [0.0, 0.64, 1.0],
        count: 3
    )!
    ctx.drawRadialGradient(
        vignetteGrad,
        startCenter: CGPoint(x: 512, y: 512),
        startRadius: 0,
        endCenter: CGPoint(x: 512, y: 512),
        endRadius: 540,
        options: []
    )

    // Faint dark dot-grid matrix substrate (rgba(255,255,255,0.035)) aligned at exact
    // half-pitch intervals so it weaves cleanly between the circular LED micro-wells.
    if pixelSize >= 128 {
        ctx.setFillColor(rgba(cs, 1.0, 1.0, 1.0, 0.035))
        let substrateBounds = wellRect.insetBy(dx: 30, dy: 30)
        for r in -1...rows {
            for c in -1...cols {
                let sx = startX + (CGFloat(c) + 0.5) * pitch
                let sy = startY + (CGFloat(r) + 0.5) * pitch
                if substrateBounds.contains(CGPoint(x: sx, y: sy)) {
                    ctx.fillEllipse(in: CGRect(x: sx - 2.0, y: sy - 2.0, width: 4.0, height: 4.0))
                }
            }
        }
    }

    // Color-matched physical LED ambient spill across the matte obsidian faceplate
    // (Warm Amber pool behind upper wings + Warm Coral pool behind lower apex)
    let upperAmbient = CGGradient(
        colorSpace: cs,
        colorComponents: [
            1.0, 0.67, 0.20, 0.115,
            1.0, 0.58, 0.18, 0.038,
            1.0, 0.50, 0.18, 0.000
        ],
        locations: [0.0, 0.46, 1.0],
        count: 3
    )!
    ctx.drawRadialGradient(
        upperAmbient,
        startCenter: CGPoint(x: 512, y: 385 + yOpticalShift),
        startRadius: 0,
        endCenter: CGPoint(x: 512, y: 398 + yOpticalShift),
        endRadius: 345,
        options: []
    )

    let lowerAmbient = CGGradient(
        colorSpace: cs,
        colorComponents: [
            1.0, 0.37, 0.26, 0.135,
            1.0, 0.34, 0.24, 0.048,
            1.0, 0.30, 0.22, 0.000
        ],
        locations: [0.0, 0.46, 1.0],
        count: 3
    )!
    ctx.drawRadialGradient(
        lowerAmbient,
        startCenter: CGPoint(x: 512, y: 618 + yOpticalShift),
        startRadius: 0,
        endCenter: CGPoint(x: 512, y: 618 + yOpticalShift),
        endRadius: 315,
        options: []
    )

    ctx.restoreGState() // End inner panel clip

    // Precision machined micro-bezel groove (dark upper shadow lip + faint bottom highlight)
    if pixelSize >= 64 {
        ctx.saveGState()
        ctx.addPath(wellPath)
        ctx.setLineWidth(2.0)
        ctx.replacePathWithStrokedPath()
        ctx.clip()
        let bezelGroove = CGGradient(
            colorSpace: cs,
            colorComponents: [
                0.0, 0.0, 0.0, 0.62,
                0.0, 0.0, 0.0, 0.22,
                1.0, 1.0, 1.0, 0.062
            ],
            locations: [0.0, 0.48, 1.0],
            count: 3
        )!
        ctx.drawLinearGradient(
            bezelGroove,
            start: CGPoint(x: 512, y: wellRect.minY),
            end: CGPoint(x: 512, y: wellRect.maxY),
            options: []
        )
        ctx.restoreGState()
    }

    // 3. LED Dot Matrix — Pass A: Unlit Recessed Micro-Wells (#22242A) for all 81 slots
    let unlitAlpha: CGFloat = pixelSize <= 16 ? 0.30 : (pixelSize <= 32 ? 0.56 : 1.0)
    for cell in cells {
        let cx = startX + CGFloat(cell.col) * pitch
        let cy = startY + CGFloat(cell.row) * pitch
        let r = wellRadius

        // Crisp lower machined rim catchlight on every circular cavity
        if pixelSize >= 64 {
            ctx.setFillColor(rgba(cs, 1.0, 1.0, 1.0, 0.060 * unlitAlpha))
            ctx.fillEllipse(in: CGRect(x: cx - r, y: cy - r + 1.8, width: r * 2, height: r * 2))
        }

        // Recessed cavity shading (#121418 upper shadow -> #22242A cavity floor)
        ctx.saveGState()
        ctx.addEllipse(in: CGRect(x: cx - r, y: cy - r, width: r * 2, height: r * 2))
        ctx.clip()
        let cavityGrad = CGGradient(
            colorSpace: cs,
            colorComponents: [
                0.071, 0.078, 0.094, unlitAlpha, // #121418 deep recessed upper wall
                0.133, 0.141, 0.165, unlitAlpha  // #22242A tactile unlit LED floor
            ],
            locations: [0.0, 1.0],
            count: 2
        )!
        ctx.drawLinearGradient(
            cavityGrad,
            start: CGPoint(x: cx, y: cy - r),
            end: CGPoint(x: cx, y: cy + r),
            options: []
        )
        ctx.restoreGState()

        // Inner circular shadow ring
        if pixelSize >= 64 {
            ctx.setStrokeColor(rgba(cs, 0.0, 0.0, 0.0, 0.72))
            ctx.setLineWidth(1.6)
            ctx.strokeEllipse(in: CGRect(x: cx - r + 0.8, y: cy - r + 0.8, width: (r - 0.8) * 2, height: (r - 0.8) * 2))
        }
    }

    // 4. LED Dot Matrix — Pass B: Soft Physical Radial LED Bloom Halo (.screen blend)
    // Screen blending spills warm luminous light naturally across neighboring dark wells.
    ctx.saveGState()
    ctx.setBlendMode(.screen)
    for cell in cells where cell.intensity > 0.01 {
        let cx = startX + CGFloat(cell.col) * pitch
        let cy = startY + CGFloat(cell.row) * pitch
        let (cr, cg, cb) = ledRGB(for: cell.colorT)
        let alpha = cell.intensity * (0.47 + smallBoost * 0.12)
        let bloomRadius = litRadius * (2.38 + cell.intensity * 0.90)

        let bloomGrad = CGGradient(
            colorSpace: cs,
            colorComponents: [
                cr, cg, cb, alpha,
                cr, cg * 0.88, cb * 0.80, alpha * 0.30,
                cr, cg * 0.72, cb * 0.65, 0.0
            ],
            locations: [0.0, 0.42, 1.0],
            count: 3
        )!
        ctx.drawRadialGradient(
            bloomGrad,
            startCenter: CGPoint(x: cx, y: cy),
            startRadius: 0,
            endCenter: CGPoint(x: cx, y: cy),
            endRadius: bloomRadius,
            options: []
        )
    }
    ctx.restoreGState()

    // 5. LED Dot Matrix — Pass C: Jewel-Like Lit LED Bodies + Specular Hot-Center Cores
    for cell in cells where cell.intensity > 0.01 {
        let cx = startX + CGFloat(cell.col) * pitch
        let cy = startY + CGFloat(cell.row) * pitch
        let (cr, cg, cb) = ledRGB(for: cell.colorT)
        let r = litRadius * 0.96

        let power = pow(cell.intensity, 0.80)
        let bodyR = lerp(0.32, cr, power)
        let bodyG = lerp(0.12, cg, power)
        let bodyB = lerp(0.08, cb, power)

        // Warm incandescent hot-center core (golden cream at amber top, peach-white at coral apex)
        let coreMix = min(1.0, (0.66 + smallBoost * 0.16) * pow(cell.intensity, 1.04))
        let hotR = lerp(bodyR, 1.00, coreMix)
        let hotG = lerp(bodyG, lerp(0.975, 0.905, cell.colorT), coreMix)
        let hotB = lerp(bodyB, lerp(0.830, 0.845, cell.colorT), coreMix)

        // Saturated deep glowing LED lens edge
        let rimR = bodyR * 0.78
        let rimG = bodyG * 0.56
        let rimB = bodyB * 0.48

        ctx.saveGState()
        ctx.addEllipse(in: CGRect(x: cx - r, y: cy - r, width: r * 2, height: r * 2))
        ctx.clip()

        let domeGrad = CGGradient(
            colorSpace: cs,
            colorComponents: [
                hotR, hotG, hotB, 1.0,
                bodyR, bodyG, bodyB, 1.0,
                rimR, rimG, rimB, 1.0
            ],
            locations: [0.0, 0.55, 1.0],
            count: 3
        )!
        ctx.drawRadialGradient(
            domeGrad,
            startCenter: CGPoint(x: cx, y: cy - r * 0.08),
            startRadius: 0,
            endCenter: CGPoint(x: cx, y: cy),
            endRadius: r,
            options: []
        )

        // Razor-crisp optical specular pinhole on top curve of each illuminated LED dome
        if cell.intensity > 0.65 && pixelSize >= 64 {
            let specGrad = CGGradient(
                colorSpace: cs,
                colorComponents: [
                    1.0, 0.99, 0.94, 0.82 * cell.intensity,
                    1.0, 0.98, 0.90, 0.00
                ],
                locations: [0.0, 1.0],
                count: 2
            )!
            ctx.drawRadialGradient(
                specGrad,
                startCenter: CGPoint(x: cx, y: cy - r * 0.22),
                startRadius: 0,
                endCenter: CGPoint(x: cx, y: cy - r * 0.16),
                endRadius: r * 0.40,
                options: []
            )
        }
        ctx.restoreGState()
    }

    // 6. Razor-sharp 1.5px top inner specular glass highlight fading down sides
    ctx.saveGState()
    let rimStrokeW: CGFloat
    if pixelSize <= 16 {
        rimStrokeW = 34.0
    } else if pixelSize <= 32 {
        rimStrokeW = 18.0
    } else if pixelSize <= 64 {
        rimStrokeW = 8.0
    } else {
        rimStrokeW = 2.6 // ~1.5px effective bright inner lip after outer seal
    }
    let rimInset = rimStrokeW / 2.0
    let rimPath = continuousSquirclePath(in: iconRect.insetBy(dx: rimInset, dy: rimInset), cornerRatio: 0.225)
    ctx.addPath(rimPath)
    ctx.setLineWidth(rimStrokeW)
    ctx.replacePathWithStrokedPath()
    ctx.clip()

    let rimGrad = CGGradient(
        colorSpace: cs,
        colorComponents: [
            1.0, 1.0, 1.0, 0.25,  // crisp overhead specular top lip
            1.0, 1.0, 1.0, 0.14,  // top corners (rgba(255,255,255,0.14))
            1.0, 1.0, 1.0, 0.045, // fading smoothly down sides
            1.0, 1.0, 1.0, 0.020, // lower side falloff
            1.0, 1.0, 1.0, 0.075  // delicate bottom edge separation on dark Docks
        ],
        locations: [0.0, 0.10, 0.35, 0.80, 1.0],
        count: 5
    )!
    ctx.drawLinearGradient(
        rimGrad,
        start: CGPoint(x: 512, y: 100),
        end: CGPoint(x: 512, y: 924),
        options: []
    )
    ctx.restoreGState()

    // Subtle 1px dark outer perimeter seal for crisp separation against pure-white Light Mode
    if pixelSize >= 64 {
        ctx.saveGState()
        ctx.addPath(continuousSquirclePath(in: iconRect.insetBy(dx: 0.75, dy: 0.75), cornerRatio: 0.225))
        ctx.setStrokeColor(rgba(cs, 0.0, 0.0, 0.0, 0.36))
        ctx.setLineWidth(1.5)
        ctx.strokePath()
        ctx.restoreGState()
    }

    ctx.restoreGState() // End master squircle clip
    return ctx.makeImage()!
}

// MARK: - PNG I/O & Contact Sheet Rendering

func writePNG(_ image: CGImage, to url: URL) throws {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw NSError(domain: "ViskIcon", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot create PNG destination at \(url.path)"])
    }
    CGImageDestinationAddImage(dest, image, nil)
    guard CGImageDestinationFinalize(dest) else {
        throw NSError(domain: "ViskIcon", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to write PNG at \(url.path)"])
    }
}

func drawLabel(_ text: String, in ctx: CGContext, x: CGFloat, y: CGFloat, size: CGFloat, weight: CTFontSymbolicTraits = [], color: CGColor, centered: Bool = false) {
    let baseFont = CTFontCreateWithName("SFProDisplay-Medium" as CFString, size, nil)
    let font = weight.isEmpty ? baseFont : (CTFontCreateCopyWithSymbolicTraits(baseFont, size, nil, weight, weight) ?? baseFont)
    let attrs: [NSAttributedString.Key: Any] = [
        NSAttributedString.Key(kCTFontAttributeName as String): font,
        NSAttributedString.Key(kCTForegroundColorAttributeName as String): color
    ]
    let attrStr = NSAttributedString(string: text, attributes: attrs)
    let line = CTLineCreateWithAttributedString(attrStr)
    let bounds = CTLineGetBoundsWithOptions(line, [])
    let drawX = centered ? (x - bounds.width / 2.0) : x
    ctx.saveGState()
    ctx.textMatrix = .identity
    ctx.textPosition = CGPoint(x: drawX, y: y)
    CTLineDraw(line, ctx)
    ctx.restoreGState()
}

/// Renders a studio contact sheet showing 512px, 128px, 64px, 32px, and 16px
/// on BOTH Dark Mode and Light Mode panels.
func renderPreviewContactSheet(images: [Int: CGImage]) -> CGImage {
    let W = 1520
    let H = 1040
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CGContext(
        data: nil, width: W, height: H, bitsPerComponent: 8, bytesPerRow: 0,
        space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    ctx.interpolationQuality = .high
    ctx.setAllowsAntialiasing(true)

    // Left half: Dark Mode macOS canvas (#131418), Right half: Light Mode macOS canvas (#ECEEF2)
    ctx.setFillColor(rgba(cs, 0.075, 0.078, 0.094, 1.0))
    ctx.fill(CGRect(x: 0, y: 0, width: W / 2, height: H))

    ctx.setFillColor(rgba(cs, 0.925, 0.933, 0.949, 1.0))
    ctx.fill(CGRect(x: W / 2, y: 0, width: W / 2, height: H))

    // Subtle hairline center divider
    ctx.setFillColor(rgba(cs, 0.5, 0.5, 0.55, 0.25))
    ctx.fill(CGRect(x: W / 2 - 1, y: 0, width: 2, height: H))

    let darkText = rgba(cs, 0.92, 0.93, 0.96, 0.92)
    let darkMuted = rgba(cs, 0.60, 0.63, 0.70, 0.85)
    let lightText = rgba(cs, 0.11, 0.12, 0.15, 0.92)
    let lightMuted = rgba(cs, 0.42, 0.45, 0.52, 0.88)

    // Headers (CGContext here is standard y-up)
    drawLabel("VISK — DARK APPEARANCE", in: ctx, x: 56, y: CGFloat(H - 64), size: 17, color: darkText)
    drawLabel("Matte Obsidian + Amber (#FFB02E) → Coral (#FF5E45) 9×9 LED Matrix", in: ctx, x: 56, y: CGFloat(H - 88), size: 13, color: darkMuted)

    drawLabel("VISK — LIGHT APPEARANCE", in: ctx, x: CGFloat(W / 2 + 56), y: CGFloat(H - 64), size: 17, color: lightText)
    drawLabel("macOS Continuous Squircle (1024px Master, 100px HIG Margin)", in: ctx, x: CGFloat(W / 2 + 56), y: CGFloat(H - 88), size: 13, color: lightMuted)

    let i512 = images[512]!
    let i128 = images[128]!
    let i64  = images[64]!
    let i32  = images[32]!
    let i16  = images[16]!

    func drawHalf(originX: CGFloat, labelColor: CGColor, mutedColor: CGColor) {
        let halfW = CGFloat(W / 2)
        let centerX = originX + halfW / 2.0

        // 512x512 Hero Preview
        let heroY: CGFloat = 390
        ctx.draw(i512, in: CGRect(x: centerX - 256, y: heroY, width: 512, height: 512))
        drawLabel("512 × 512 px", in: ctx, x: centerX, y: heroY - 24, size: 13, color: mutedColor, centered: true)

        // Bottom strip: 128px, 64px, 32px, 16px + 4x pixel-inspect of 32px & 16px
        let baselineY: CGFloat = 140
        let x128 = originX + 76
        let x64  = x128 + 128 + 56
        let x32  = x64  + 64  + 56
        let x16  = x32  + 32  + 48
        let xZ32 = x16  + 16  + 58
        let xZ16 = xZ32 + 64  + 32

        ctx.draw(i128, in: CGRect(x: x128, y: baselineY, width: 128, height: 128))
        drawLabel("128 px", in: ctx, x: x128 + 64, y: baselineY - 26, size: 12, color: mutedColor, centered: true)

        ctx.draw(i64, in: CGRect(x: x64, y: baselineY + 32, width: 64, height: 64))
        drawLabel("64 px", in: ctx, x: x64 + 32, y: baselineY - 26, size: 12, color: mutedColor, centered: true)

        ctx.draw(i32, in: CGRect(x: x32, y: baselineY + 48, width: 32, height: 32))
        drawLabel("32 px", in: ctx, x: x32 + 16, y: baselineY - 26, size: 12, color: mutedColor, centered: true)

        ctx.draw(i16, in: CGRect(x: x16, y: baselineY + 56, width: 16, height: 16))
        drawLabel("16 px", in: ctx, x: x16 + 8, y: baselineY - 26, size: 12, color: mutedColor, centered: true)

        // Pixel-exact zoomed inspection boxes (2x for 32px, 4x for 16px)
        ctx.saveGState()
        ctx.interpolationQuality = .none
        ctx.draw(i32, in: CGRect(x: xZ32, y: baselineY + 32, width: 64, height: 64))
        ctx.draw(i16, in: CGRect(x: xZ16, y: baselineY + 32, width: 64, height: 64))
        ctx.restoreGState()
        drawLabel("32px @2×", in: ctx, x: xZ32 + 32, y: baselineY - 26, size: 11, color: labelColor, centered: true)
        drawLabel("16px @4×", in: ctx, x: xZ16 + 32, y: baselineY - 26, size: 11, color: labelColor, centered: true)
    }

    drawHalf(originX: 0, labelColor: darkText, mutedColor: darkMuted)
    drawHalf(originX: CGFloat(W / 2), labelColor: lightText, mutedColor: lightMuted)

    return ctx.makeImage()!
}

// MARK: - Main Execution

let scriptURL = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
let workspaceRoot = scriptURL.deletingLastPathComponent().deletingLastPathComponent()
let assetsDir = workspaceRoot.appendingPathComponent("assets", isDirectory: true)
let icnsOutputURL = assetsDir.appendingPathComponent("AppIcon.icns")
let assetPreviewURL = assetsDir.appendingPathComponent("icon_preview.png")
let tmpPreviewURL = URL(fileURLWithPath: "/tmp/visk_icon_preview.png")
let tmpIconsetURL = URL(fileURLWithPath: "/tmp/visk_iconset.iconset", isDirectory: true)

let fm = FileManager.default
try? fm.removeItem(at: tmpIconsetURL)
try fm.createDirectory(at: tmpIconsetURL, withIntermediateDirectories: true)
try fm.createDirectory(at: assetsDir, withIntermediateDirectories: true)

let iconsetEntries: [(name: String, pixels: Int)] = [
    ("icon_16x16.png",      16),
    ("icon_16x16@2x.png",   32),
    ("icon_32x32.png",      32),
    ("icon_32x32@2x.png",   64),
    ("icon_128x128.png",    128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png",    256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png",    512),
    ("icon_512x512@2x.png", 1024),
]

// Render each distinct resolution once natively for maximum precision
var renderedBySize: [Int: CGImage] = [:]
for size in Set(iconsetEntries.map { $0.pixels }).sorted() {
    renderedBySize[size] = renderViskIcon(pixelSize: size)
}

for entry in iconsetEntries {
    let dest = tmpIconsetURL.appendingPathComponent(entry.name)
    try writePNG(renderedBySize[entry.pixels]!, to: dest)
}

// Compile AppIcon.icns via /usr/bin/iconutil
let proc = Process()
proc.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
proc.arguments = ["-c", "icns", tmpIconsetURL.path, "-o", icnsOutputURL.path]
try proc.run()
proc.waitUntilExit()
guard proc.terminationStatus == 0 else {
    fputs("ERROR: iconutil failed with status \(proc.terminationStatus)\n", stderr)
    exit(1)
}

// Render & save preview contact sheets
let previewImage = renderPreviewContactSheet(images: renderedBySize)
try writePNG(previewImage, to: tmpPreviewURL)
try writePNG(previewImage, to: assetPreviewURL)

// Clean up temporary iconset directory
try? fm.removeItem(at: tmpIconsetURL)

let attrs = try fm.attributesOfItem(atPath: icnsOutputURL.path)
let fileSize = (attrs[.size] as? NSNumber)?.intValue ?? 0
print("Compiled \(icnsOutputURL.path) (\(fileSize) bytes)")
print("Saved preview contact sheets to \(tmpPreviewURL.path) and \(assetPreviewURL.path)")
