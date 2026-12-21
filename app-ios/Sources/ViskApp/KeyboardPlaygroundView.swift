import SwiftUI
import UIKit

/// Real UIKit text fields to try the keyboard on. Each one asks for a different keyboard type, return key and
/// capitalisation, like the places you type every day, so the keyboard can be checked without leaving the app.
struct KeyboardPlaygroundView: View {
    var autoFocusMessage: Bool = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    PlaygroundTextView(autoFocus: autoFocusMessage)
                        .frame(minHeight: 140)
                } header: {
                    Text("Message")
                } footer: {
                    Text("Hold the globe key to pick Visk. Sentence caps, autocorrect and predictions are on here.")
                }

                Section("Fields") {
                    PlaygroundField(placeholder: "Search the web", systemImage: "magnifyingglass") { field in
                        field.keyboardType = .webSearch
                        field.returnKeyType = .search
                        field.autocapitalizationType = .none
                        field.enablesReturnKeyAutomatically = true
                    }
                    PlaygroundField(placeholder: "Email", systemImage: "envelope") { field in
                        field.keyboardType = .emailAddress
                        field.textContentType = .emailAddress
                        field.returnKeyType = .next
                        field.autocapitalizationType = .none
                        field.autocorrectionType = .no
                    }
                    PlaygroundField(placeholder: "Website", systemImage: "link") { field in
                        field.keyboardType = .URL
                        field.textContentType = .URL
                        field.returnKeyType = .go
                        field.autocapitalizationType = .none
                        field.autocorrectionType = .no
                        field.enablesReturnKeyAutomatically = true
                    }
                    PlaygroundField(placeholder: "Post", systemImage: "number") { field in
                        field.keyboardType = .twitter
                        field.returnKeyType = .send
                        field.enablesReturnKeyAutomatically = true
                    }
                    PlaygroundField(placeholder: "Name", systemImage: "person") { field in
                        field.autocapitalizationType = .words
                        field.returnKeyType = .done
                    }
                    PlaygroundField(placeholder: "Username", systemImage: "at") { field in
                        field.keyboardType = .asciiCapable
                        field.textContentType = .username
                        field.autocapitalizationType = .none
                        field.autocorrectionType = .no
                    }
                    PlaygroundField(placeholder: "Amount", systemImage: "creditcard") { field in
                        field.keyboardType = .decimalPad
                    }
                    PlaygroundField(placeholder: "Numbers and punctuation", systemImage: "textformat.123") { field in
                        field.keyboardType = .numbersAndPunctuation
                        field.returnKeyType = .done
                    }
                }
            }
            .scrollDismissesKeyboard(.interactively)
            .navigationTitle("Try the keyboard")
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}

/// A single-line UITextField configured through UIKit, so every text trait the keyboard reads is set exactly.
private struct PlaygroundField: UIViewRepresentable {
    let placeholder: String
    let systemImage: String
    let configure: (UITextField) -> Void

    func makeUIView(context: Context) -> UITextField {
        let field = UITextField()
        field.placeholder = placeholder
        field.font = .preferredFont(forTextStyle: .body)
        field.adjustsFontForContentSizeCategory = true
        field.clearButtonMode = .whileEditing
        field.delegate = context.coordinator
        let icon = UIImageView(image: UIImage(systemName: systemImage))
        icon.tintColor = .secondaryLabel
        icon.contentMode = .center
        icon.frame = CGRect(x: 0, y: 0, width: 30, height: 22)
        field.leftView = icon
        field.leftViewMode = .always
        field.setContentHuggingPriority(.defaultLow, for: .horizontal)
        configure(field)
        return field
    }

    func updateUIView(_ uiView: UITextField, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator() }

    final class Coordinator: NSObject, UITextFieldDelegate {
        func textFieldShouldReturn(_ textField: UITextField) -> Bool {
            textField.resignFirstResponder()
            return true
        }
    }
}

/// A multi-line UITextView, like a notes or chat composer.
private struct PlaygroundTextView: UIViewRepresentable {
    var autoFocus: Bool

    func makeUIView(context: Context) -> UITextView {
        let view = UITextView()
        view.font = .preferredFont(forTextStyle: .body)
        view.adjustsFontForContentSizeCategory = true
        view.backgroundColor = .clear
        view.textContainerInset = UIEdgeInsets(top: 8, left: 0, bottom: 8, right: 0)
        view.textContainer.lineFragmentPadding = 0
        view.autocapitalizationType = .sentences
        view.autocorrectionType = .yes
        view.spellCheckingType = .yes
        if autoFocus {
            DispatchQueue.main.async {
                view.becomeFirstResponder()
            }
        }
        return view
    }

    func updateUIView(_ uiView: UITextView, context: Context) {}
}
