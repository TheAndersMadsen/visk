import UIKit

@MainActor
public protocol ViskEmojiPanelDelegate: AnyObject {
    func emojiPanelDidSelect(_ emoji: String)
    func emojiPanelDidTapAlphabet()
    func emojiPanelDidTriggerBackspace(deleteWord: Bool)
    func emojiPanelPlayFeedback(_ kind: KeyFeedbackKind)
}

/// Lightweight emoji keyboard: horizontally paged grid, category strip, recents.
/// One reusable label per visible cell, so it stays cheap inside the keyboard extension's memory budget.
public final class ViskEmojiPanelView: UIView {
    public weak var delegate: ViskEmojiPanelDelegate?

    private struct Section {
        let category: ViskEmojiCategory
        let emojis: [String]
    }

    private static let recentsKey = "visk.recentEmoji"
    private static let maxRecents = 32

    private var theme: ViskKeyboardTheme
    private var sections: [Section] = []
    private let isDanishUI = Locale.preferredLanguages.first?.hasPrefix("da") == true

    private let titleLabel = UILabel()
    private let layout = UICollectionViewFlowLayout()
    private lazy var collectionView = UICollectionView(frame: .zero, collectionViewLayout: layout)
    private let bottomBar = UIView()
    private let alphabetButton = UIButton(type: .custom)
    private let backspaceButton = UIButton(type: .custom)
    private var categoryButtons: [UIButton] = []
    private var currentSectionIndex = 0
    private let backspaceTimer = MainThreadTimer()
    private var backspaceHoldStart: CFTimeInterval = 0

    public init(theme: ViskKeyboardTheme) {
        self.theme = theme
        super.init(frame: .zero)
        setup()
        reloadSections()
        applyTheme(theme)
    }

    public required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    private func setup() {
        backgroundColor = .clear
        isMultipleTouchEnabled = false

        titleLabel.font = UIFont.systemFont(ofSize: 12.0, weight: .semibold)
        addSubview(titleLabel)

        layout.scrollDirection = .horizontal
        layout.minimumLineSpacing = 0
        layout.minimumInteritemSpacing = 0
        layout.sectionInset = UIEdgeInsets(top: 0, left: 0, bottom: 0, right: 14)
        collectionView.backgroundColor = .clear
        collectionView.showsHorizontalScrollIndicator = false
        collectionView.alwaysBounceHorizontal = true
        collectionView.delaysContentTouches = false
        collectionView.dataSource = self
        collectionView.delegate = self
        collectionView.register(EmojiCell.self, forCellWithReuseIdentifier: EmojiCell.reuseID)
        addSubview(collectionView)

        addSubview(bottomBar)

        alphabetButton.setTitle("ABC", for: .normal)
        alphabetButton.titleLabel?.font = UIFont.systemFont(ofSize: 15.0, weight: .regular)
        alphabetButton.accessibilityLabel = isDanishUI ? "Bogstaver" : "Letters"
        alphabetButton.addTarget(self, action: #selector(onAlphabetDown), for: .touchDown)
        alphabetButton.addTarget(self, action: #selector(onAlphabet), for: .touchUpInside)
        bottomBar.addSubview(alphabetButton)

        let symbolConfig = UIImage.SymbolConfiguration(pointSize: 17.0, weight: .regular)
        backspaceButton.setImage(UIImage(systemName: "delete.left", withConfiguration: symbolConfig), for: .normal)
        backspaceButton.accessibilityLabel = isDanishUI ? "Slet" : "Delete"
        backspaceButton.addTarget(self, action: #selector(onBackspaceDown), for: .touchDown)
        backspaceButton.addTarget(self, action: #selector(onBackspaceUp), for: [.touchUpInside, .touchUpOutside, .touchCancel])
        bottomBar.addSubview(backspaceButton)
    }

    // Touches on empty panel areas must not fall through to the letter keys underneath.
    public override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {}
    public override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {}
    public override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {}
    public override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {}

    public func applyTheme(_ theme: ViskKeyboardTheme) {
        self.theme = theme
        let secondary = theme.isDark ? UIColor(white: 1.0, alpha: 0.55) : UIColor(white: 0.0, alpha: 0.45)
        titleLabel.textColor = secondary
        alphabetButton.setTitleColor(theme.primaryGlyphColor, for: .normal)
        backspaceButton.tintColor = theme.primaryGlyphColor
        refreshCategoryTints()
    }

    /// Rebuild sections (picks up new recents). Call each time the panel is shown.
    public func reloadSections() {
        let recents = UserDefaults.standard.stringArray(forKey: Self.recentsKey) ?? []
        var built: [Section] = []
        if !recents.isEmpty {
            built.append(Section(category: .recent, emojis: recents))
        }
        for category in ViskEmojiCategory.allCases where category != .recent {
            built.append(Section(category: category, emojis: category.emojis))
        }
        sections = built
        rebuildCategoryButtons()
        collectionView.reloadData()
        collectionView.setContentOffset(.zero, animated: false)
        currentSectionIndex = 0
        updateTitle()
    }

    private func rebuildCategoryButtons() {
        categoryButtons.forEach { $0.removeFromSuperview() }
        let config = UIImage.SymbolConfiguration(pointSize: 15.0, weight: .regular)
        categoryButtons = sections.enumerated().map { index, section in
            let button = UIButton(type: .custom)
            button.tag = index
            button.setImage(UIImage(systemName: section.category.symbolName, withConfiguration: config), for: .normal)
            button.accessibilityLabel = section.category.title(danish: isDanishUI).capitalized
            button.addTarget(self, action: #selector(onCategory(_:)), for: .touchUpInside)
            bottomBar.addSubview(button)
            return button
        }
        refreshCategoryTints()
        setNeedsLayout()
    }

    private func refreshCategoryTints() {
        let inactive = theme.isDark ? UIColor(white: 1.0, alpha: 0.45) : UIColor(white: 0.0, alpha: 0.38)
        for (index, button) in categoryButtons.enumerated() {
            button.tintColor = (index == currentSectionIndex) ? theme.primaryGlyphColor : inactive
        }
    }

    private func updateTitle() {
        guard sections.indices.contains(currentSectionIndex) else { return }
        titleLabel.text = sections[currentSectionIndex].category.title(danish: isDanishUI)
    }

    private func recordRecent(_ emoji: String) {
        var recents = UserDefaults.standard.stringArray(forKey: Self.recentsKey) ?? []
        recents.removeAll { $0 == emoji }
        recents.insert(emoji, at: 0)
        if recents.count > Self.maxRecents {
            recents.removeLast(recents.count - Self.maxRecents)
        }
        UserDefaults.standard.set(recents, forKey: Self.recentsKey)
    }

    // MARK: - Layout

    public override func layoutSubviews() {
        super.layoutSubviews()
        let w = bounds.width
        let h = bounds.height
        guard w > 40, h > 60 else { return }

        let sidePad: CGFloat = 10.0
        let barH: CGFloat = 40.0
        let titleH: CGFloat = 20.0
        bottomBar.frame = CGRect(x: 0, y: h - barH, width: w, height: barH)
        titleLabel.frame = CGRect(x: sidePad + 4, y: 2, width: w - sidePad * 2, height: titleH)

        let gridTop = titleH + 2
        let gridH = max(40.0, h - barH - gridTop - 2)
        let rows = gridH >= 150 ? 4 : 3
        let cell = floor(min(gridH / CGFloat(rows), 46.0))
        layout.itemSize = CGSize(width: cell, height: cell)
        collectionView.frame = CGRect(x: sidePad, y: gridTop + floor((gridH - cell * CGFloat(rows)) * 0.5), width: w - sidePad, height: cell * CGFloat(rows))
        collectionView.contentInset = UIEdgeInsets(top: 0, left: 0, bottom: 0, right: sidePad)
        layout.invalidateLayout()

        // [ABC] [categories...] [delete]
        let sideW: CGFloat = 54.0
        alphabetButton.frame = CGRect(x: sidePad, y: 0, width: sideW, height: barH)
        backspaceButton.frame = CGRect(x: w - sidePad - sideW, y: 0, width: sideW, height: barH)
        let stripX = alphabetButton.frame.maxX + 4
        let stripW = backspaceButton.frame.minX - 4 - stripX
        let count = max(1, categoryButtons.count)
        let slot = stripW / CGFloat(count)
        for (index, button) in categoryButtons.enumerated() {
            button.frame = CGRect(x: stripX + CGFloat(index) * slot, y: 0, width: slot, height: barH)
        }
    }

    // MARK: - Actions

    @objc private func onAlphabetDown() {
        delegate?.emojiPanelPlayFeedback(.modifier)
    }

    @objc private func onAlphabet() {
        backspaceTimer.cancel()
        delegate?.emojiPanelDidTapAlphabet()
    }

    @objc private func onCategory(_ sender: UIButton) {
        guard sections.indices.contains(sender.tag), !sections[sender.tag].emojis.isEmpty else { return }
        delegate?.emojiPanelPlayFeedback(.modifier)
        collectionView.scrollToItem(at: IndexPath(item: 0, section: sender.tag), at: .left, animated: false)
        currentSectionIndex = sender.tag
        refreshCategoryTints()
        updateTitle()
    }

    @objc private func onBackspaceDown() {
        delegate?.emojiPanelPlayFeedback(.delete)
        delegate?.emojiPanelDidTriggerBackspace(deleteWord: false)
        backspaceHoldStart = CACurrentMediaTime()
        backspaceTimer.schedule(after: 0.45) { [weak self] in
            guard let self else { return }
            self.backspaceTimer.schedule(after: 0.085, repeats: true) { [weak self] in
                guard let self else { return }
                let words = CACurrentMediaTime() - self.backspaceHoldStart >= 1.9
                self.delegate?.emojiPanelDidTriggerBackspace(deleteWord: words)
                self.delegate?.emojiPanelPlayFeedback(.delete)
            }
        }
    }

    @objc private func onBackspaceUp() {
        backspaceTimer.cancel()
    }
}

// MARK: - Collection view

extension ViskEmojiPanelView: UICollectionViewDataSource, UICollectionViewDelegate {
    public func numberOfSections(in collectionView: UICollectionView) -> Int {
        sections.count
    }

    public func collectionView(_ collectionView: UICollectionView, numberOfItemsInSection section: Int) -> Int {
        sections[section].emojis.count
    }

    public func collectionView(_ collectionView: UICollectionView, cellForItemAt indexPath: IndexPath) -> UICollectionViewCell {
        let cell = collectionView.dequeueReusableCell(withReuseIdentifier: EmojiCell.reuseID, for: indexPath) as! EmojiCell
        cell.configure(emoji: sections[indexPath.section].emojis[indexPath.item], size: layout.itemSize.height, isDark: theme.isDark)
        return cell
    }

    public func collectionView(_ collectionView: UICollectionView, didSelectItemAt indexPath: IndexPath) {
        collectionView.deselectItem(at: indexPath, animated: false)
        let emoji = sections[indexPath.section].emojis[indexPath.item]
        delegate?.emojiPanelPlayFeedback(.character)
        delegate?.emojiPanelDidSelect(emoji)
        recordRecent(emoji)
    }

    public func scrollViewDidScroll(_ scrollView: UIScrollView) {
        // The category whose first emoji is left of the viewport's left third is the current one.
        let probeX = scrollView.contentOffset.x + scrollView.bounds.width * 0.33
        var index = 0
        for section in 0..<sections.count {
            guard let attrs = layout.layoutAttributesForItem(at: IndexPath(item: 0, section: section)) else { continue }
            if attrs.frame.minX <= probeX { index = section } else { break }
        }
        if index != currentSectionIndex {
            currentSectionIndex = index
            refreshCategoryTints()
            updateTitle()
        }
    }
}

private final class EmojiCell: UICollectionViewCell {
    static let reuseID = "EmojiCell"
    private let label = UILabel()
    private let highlightLayer = CALayer()

    override init(frame: CGRect) {
        super.init(frame: frame)
        highlightLayer.cornerRadius = 8.0
        highlightLayer.cornerCurve = .continuous
        highlightLayer.isHidden = true
        contentView.layer.addSublayer(highlightLayer)
        label.textAlignment = .center
        label.adjustsFontSizeToFitWidth = false
        contentView.addSubview(label)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func configure(emoji: String, size: CGFloat, isDark: Bool) {
        label.text = emoji
        label.font = UIFont.systemFont(ofSize: floor(size * 0.70))
        label.accessibilityLabel = emoji
        highlightLayer.backgroundColor = (isDark ? UIColor(white: 1.0, alpha: 0.16) : UIColor(white: 0.0, alpha: 0.08)).cgColor
    }

    override var isHighlighted: Bool {
        didSet {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            highlightLayer.isHidden = !isHighlighted
            CATransaction.commit()
        }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        label.frame = contentView.bounds
        highlightLayer.frame = contentView.bounds.insetBy(dx: 1, dy: 1)
    }
}
