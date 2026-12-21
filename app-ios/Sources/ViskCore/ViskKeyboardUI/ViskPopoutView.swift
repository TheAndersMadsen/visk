import UIKit

public final class ViskPopoutView: UIView {
    private var theme: ViskKeyboardTheme

    // Single-key elevated popout
    private let calloutShapeLayer = CAShapeLayer()
    private let calloutGlyphLabel = UILabel()

    // Long-press horizontal accent picker
    private let accentContainer = UIView()
    private var accentButtons: [UILabel] = []
    private var accentOptions: [String] = []
    private var selectedAccentIndex: Int = 0
    private var accentCellWidth: CGFloat = 38
    private var accentBarFrame: CGRect = .zero

    public var isShowingAccents: Bool { !accentContainer.isHidden }
    public var selectedAccent: String? {
        guard isShowingAccents, accentOptions.indices.contains(selectedAccentIndex) else { return nil }
        return accentOptions[selectedAccentIndex]
    }

    public init(theme: ViskKeyboardTheme) {
        self.theme = theme
        super.init(frame: .zero)
        isUserInteractionEnabled = false
        clipsToBounds = false

        calloutShapeLayer.shadowOffset = CGSize(width: 0, height: 4)
        calloutShapeLayer.shadowRadius = 10
        calloutShapeLayer.isHidden = true
        layer.addSublayer(calloutShapeLayer)

        calloutGlyphLabel.textAlignment = .center
        calloutGlyphLabel.font = UIFont.systemFont(ofSize: 34, weight: .regular)
        calloutGlyphLabel.isHidden = true
        addSubview(calloutGlyphLabel)

        accentContainer.layer.cornerRadius = 12
        accentContainer.layer.cornerCurve = .continuous
        accentContainer.layer.borderWidth = 0.5
        accentContainer.layer.shadowOffset = CGSize(width: 0, height: 5)
        accentContainer.layer.shadowRadius = 12
        accentContainer.isHidden = true
        addSubview(accentContainer)

        applyTheme(theme)
    }

    public required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    public func applyTheme(_ theme: ViskKeyboardTheme) {
        self.theme = theme
        calloutShapeLayer.fillColor = theme.popoutFill.cgColor
        calloutShapeLayer.strokeColor = theme.popoutBorder.cgColor
        calloutShapeLayer.lineWidth = 0.5
        calloutShapeLayer.shadowColor = UIColor.black.cgColor
        calloutShapeLayer.shadowOpacity = theme.popoutShadowOpacity
        calloutGlyphLabel.textColor = theme.primaryGlyphColor

        accentContainer.backgroundColor = theme.popoutFill
        accentContainer.layer.borderColor = theme.popoutBorder.cgColor
        accentContainer.layer.shadowColor = UIColor.black.cgColor
        accentContainer.layer.shadowOpacity = theme.popoutShadowOpacity
        refreshAccentHighlights()
    }

    public func showPopout(for glyph: String, keyFrame: CGRect) {
        // No implicit layer animations: the callout must jump to the new key on the same frame.
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        hideAccents()

        let extraWidth: CGFloat = 12.0
        let headHeight: CGFloat = 52.0
        let neckHeight: CGFloat = 8.0
        let totalHeadWidth = max(keyFrame.width + extraWidth, 44.0)

        var headX = keyFrame.midX - totalHeadWidth * 0.5
        headX = max(4.0, min(bounds.width - totalHeadWidth - 4.0, headX))
        let headY = max(2.0, keyFrame.minY - headHeight - neckHeight + 4.0)
        let headRect = CGRect(x: headX, y: headY, width: totalHeadWidth, height: headHeight)

        let path = makeCalloutPath(headRect: headRect, stemRect: keyFrame)
        calloutShapeLayer.path = path.cgPath
        calloutShapeLayer.shadowPath = path.cgPath
        calloutShapeLayer.isHidden = false

        calloutGlyphLabel.text = glyph
        calloutGlyphLabel.font = UIFont.systemFont(ofSize: glyph.count > 1 ? 24 : 34, weight: .regular)
        calloutGlyphLabel.frame = headRect.insetBy(dx: 2, dy: 2)
        calloutGlyphLabel.isHidden = false
    }

    public func showAccents(_ options: [String], anchorKeyFrame: CGRect) {
        guard !options.isEmpty else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        calloutShapeLayer.isHidden = true
        calloutGlyphLabel.isHidden = true

        accentOptions = options
        accentButtons.forEach { $0.removeFromSuperview() }
        accentButtons.removeAll()

        let cellHeight: CGFloat = 46
        let padding: CGFloat = 5
        let maxAvailableWidth = max(120, bounds.width - 12)
        accentCellWidth = min(40.0, max(30.0, floor((maxAvailableWidth - padding * 2) / CGFloat(options.count))))

        let barWidth = CGFloat(options.count) * accentCellWidth + padding * 2
        let barHeight = cellHeight + padding * 2

        // Align the default option directly over the anchor key when possible, clamped to bounds.
        var barX = anchorKeyFrame.midX - accentCellWidth * 0.5 - padding
        if barX + barWidth > bounds.width - 6 {
            barX = bounds.width - 6 - barWidth
        }
        if barX < 6 {
            barX = 6
        }
        let barY = max(2.0, anchorKeyFrame.minY - barHeight - 8.0)

        accentBarFrame = CGRect(x: barX, y: barY, width: barWidth, height: barHeight)
        accentContainer.frame = accentBarFrame
        accentContainer.isHidden = false

        // Select whichever cell aligns closest to the anchor key
        let initialRelativeX = anchorKeyFrame.midX - (barX + padding)
        selectedAccentIndex = max(0, min(options.count - 1, Int(floor(initialRelativeX / accentCellWidth))))

        for (index, option) in options.enumerated() {
            let label = UILabel()
            label.text = option
            label.textAlignment = .center
            label.font = UIFont.systemFont(ofSize: option.count > 1 ? 18 : 24, weight: .regular)
            label.layer.cornerRadius = 8
            label.layer.cornerCurve = .continuous
            label.clipsToBounds = true
            label.frame = CGRect(
                x: padding + CGFloat(index) * accentCellWidth,
                y: padding,
                width: accentCellWidth,
                height: cellHeight
            )
            accentContainer.addSubview(label)
            accentButtons.append(label)
        }

        refreshAccentHighlights()
    }

    /// Updates highlighted accent index based on finger X coordinate. Returns true if index changed.
    @discardableResult
    public func updateAccentSelection(at point: CGPoint) -> Bool {
        guard isShowingAccents, !accentOptions.isEmpty else { return false }
        let padding: CGFloat = 5
        let localX = point.x - (accentBarFrame.minX + padding)
        let newIndex = max(0, min(accentOptions.count - 1, Int(floor(localX / accentCellWidth))))
        guard newIndex != selectedAccentIndex else { return false }
        selectedAccentIndex = newIndex
        refreshAccentHighlights()
        return true
    }

    public func hideAll() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        calloutShapeLayer.isHidden = true
        calloutGlyphLabel.isHidden = true
        hideAccents()
    }

    private func hideAccents() {
        accentContainer.isHidden = true
        accentOptions.removeAll()
        accentButtons.forEach { $0.removeFromSuperview() }
        accentButtons.removeAll()
    }

    private func refreshAccentHighlights() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        for (idx, label) in accentButtons.enumerated() {
            if idx == selectedAccentIndex {
                label.backgroundColor = UIColor.systemBlue
                label.textColor = .white
            } else {
                label.backgroundColor = .clear
                label.textColor = theme.primaryGlyphColor
            }
        }
    }

    private func makeCalloutPath(headRect: CGRect, stemRect: CGRect) -> UIBezierPath {
        let r: CGFloat = 11.0
        let sr: CGFloat = 10.0
        let path = UIBezierPath()

        // Start top-left of elevated head
        path.move(to: CGPoint(x: headRect.minX + r, y: headRect.minY))
        path.addLine(to: CGPoint(x: headRect.maxX - r, y: headRect.minY))
        path.addQuadCurve(
            to: CGPoint(x: headRect.maxX, y: headRect.minY + r),
            controlPoint: CGPoint(x: headRect.maxX, y: headRect.minY)
        )
        path.addLine(to: CGPoint(x: headRect.maxX, y: headRect.maxY - r * 0.6))

        // Smooth neck curve down to stem right edge
        path.addCurve(
            to: CGPoint(x: stemRect.maxX, y: stemRect.minY + 10),
            controlPoint1: CGPoint(x: headRect.maxX, y: headRect.maxY + 4),
            controlPoint2: CGPoint(x: stemRect.maxX, y: stemRect.minY - 2)
        )
        path.addLine(to: CGPoint(x: stemRect.maxX, y: stemRect.maxY - sr))
        path.addQuadCurve(
            to: CGPoint(x: stemRect.maxX - sr, y: stemRect.maxY),
            controlPoint: CGPoint(x: stemRect.maxX, y: stemRect.maxY)
        )
        path.addLine(to: CGPoint(x: stemRect.minX + sr, y: stemRect.maxY))
        path.addQuadCurve(
            to: CGPoint(x: stemRect.minX, y: stemRect.maxY - sr),
            controlPoint: CGPoint(x: stemRect.minX, y: stemRect.maxY)
        )
        path.addLine(to: CGPoint(x: stemRect.minX, y: stemRect.minY + 10))

        // Smooth neck curve back up to head left edge
        path.addCurve(
            to: CGPoint(x: headRect.minX, y: headRect.maxY - r * 0.6),
            controlPoint1: CGPoint(x: stemRect.minX, y: stemRect.minY - 2),
            controlPoint2: CGPoint(x: headRect.minX, y: headRect.maxY + 4)
        )
        path.addLine(to: CGPoint(x: headRect.minX, y: headRect.minY + r))
        path.addQuadCurve(
            to: CGPoint(x: headRect.minX + r, y: headRect.minY),
            controlPoint: CGPoint(x: headRect.minX, y: headRect.minY)
        )
        path.close()
        return path
    }
}
