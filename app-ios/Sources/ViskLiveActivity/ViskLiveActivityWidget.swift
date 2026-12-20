import ActivityKit
import AppIntents
import SwiftUI
import WidgetKit
import ViskCore

private extension Color {
    static let viskAmber = Color(red: 1.0, green: 0.690, blue: 0.180)
    static let viskCoral = Color(red: 1.0, green: 0.369, blue: 0.271)
}

struct ViskLEDStripView: View {
    let phase: ViskLivePhase
    let rmsLevel: Float

    var body: some View {
        HStack(spacing: 4) {
            ForEach(0..<7, id: \.self) { index in
                let centerDist = abs(Double(index) - 3.0) / 3.0
                let activeThreshold = phase == .listening
                    ? max(0.25, Double(rmsLevel) * (1.15 - centerDist * 0.55))
                    : (phase == .processing ? 0.55 : 0.18)
                let height = phase == .ready ? 5.0 : max(5.0, min(18.0, 5.0 + activeThreshold * 14.0))
                Capsule()
                    .fill(
                        LinearGradient(
                            colors: [.viskAmber, .viskCoral],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                    .opacity(phase == .ready ? 0.45 : 1.0)
                    .frame(width: 3.5, height: height)
            }
        }
        .frame(height: 18)
    }
}

struct ViskLiveActivityWidget: Widget {
    var body: some WidgetConfiguration {
        ActivityConfiguration(for: ViskFlowAttributes.self) { context in
            lockScreenBanner(context: context)
                .activityBackgroundTint(Color(red: 0.08, green: 0.085, blue: 0.105).opacity(0.86))
                .activitySystemActionForegroundColor(.viskAmber)
        } dynamicIsland: { context in
            DynamicIsland {
                DynamicIslandExpandedRegion(.leading) {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(
                                LinearGradient(colors: [.viskAmber, .viskCoral], startPoint: .top, endPoint: .bottom)
                            )
                            .frame(width: 9, height: 9)
                            .shadow(color: .viskCoral.opacity(0.8), radius: 4)
                        Text("Visk")
                            .font(.headline.weight(.semibold))
                            .foregroundStyle(.white)
                        Text(context.state.languageBadge)
                            .font(.caption2.weight(.bold))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(.white.opacity(0.14), in: Capsule())
                            .foregroundStyle(.white.opacity(0.85))
                    }
                }
                DynamicIslandExpandedRegion(.trailing) {
                    HStack(spacing: 6) {
                        Text(context.state.phase.label)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(context.state.phase == .listening ? Color.viskAmber : .secondary)
                        if context.state.elapsedSeconds > 0 {
                            Text(formattedClock(context.state.elapsedSeconds))
                                .font(.caption.monospacedDigit().weight(.medium))
                                .foregroundStyle(.white.opacity(0.8))
                        }
                    }
                }
                DynamicIslandExpandedRegion(.bottom) {
                    HStack(spacing: 12) {
                        ViskLEDStripView(phase: context.state.phase, rmsLevel: context.state.rmsLevel)
                        Text(previewText(for: context))
                            .font(.subheadline)
                            .foregroundStyle(.white.opacity(0.92))
                            .lineLimit(1)
                            .truncationMode(.head)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Button(intent: StopViskFlowSessionIntent()) {
                            Label("Stop", systemImage: "stop.fill")
                                .font(.caption.weight(.semibold))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(Color.red.opacity(0.24), in: Capsule())
                                .foregroundStyle(Color(red: 1.0, green: 0.45, blue: 0.42))
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.top, 4)
                }
            } compactLeading: {
                // Icon-only for crisp fit inside iPhone Duo's narrow vertical Dynamic Island (zero "🎙 V ..." truncation!)
                Image(systemName: context.state.phase == .listening ? "waveform" : "mic.fill")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(
                        LinearGradient(colors: [.viskAmber, .viskCoral], startPoint: .top, endPoint: .bottom)
                    )
            } compactTrailing: {
                Text(context.state.phase == .listening ? formattedClock(context.state.elapsedSeconds) : context.state.languageBadge)
                    .font(.caption2.monospacedDigit().weight(.bold))
                    .foregroundStyle(context.state.phase == .listening ? Color.viskCoral : Color.viskAmber)
            } minimal: {
                Image(systemName: "mic.fill")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(
                        LinearGradient(colors: [.viskAmber, .viskCoral], startPoint: .top, endPoint: .bottom)
                    )
            }
        }
    }

    @ViewBuilder
    private func lockScreenBanner(context: ActivityViewContext<ViskFlowAttributes>) -> some View {
        HStack(spacing: 12) {
            ZStack {
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(Color.white.opacity(0.08))
                    .frame(width: 42, height: 42)
                Image(systemName: context.state.phase == .listening ? "waveform" : "mic.fill")
                    .font(.system(size: 18, weight: .semibold))
                    .foregroundStyle(
                        LinearGradient(colors: [.viskAmber, .viskCoral], startPoint: .top, endPoint: .bottom)
                    )
            }

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text("Visk · \(context.state.phase.label)")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.white)
                    Text(context.state.languageBadge)
                        .font(.caption2.weight(.bold))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1.5)
                        .background(Color.white.opacity(0.14), in: Capsule())
                        .foregroundStyle(.white.opacity(0.85))
                }
                Text(previewText(for: context))
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.76))
                    .lineLimit(1)
                    .truncationMode(.head)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            ViskLEDStripView(phase: context.state.phase, rmsLevel: context.state.rmsLevel)

            Button(intent: StopViskFlowSessionIntent()) {
                Image(systemName: "stop.fill")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(.white)
                    .frame(width: 30, height: 30)
                    .background(Color.red.opacity(0.82), in: Circle())
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
    }

    private func previewText(for context: ActivityViewContext<ViskFlowAttributes>) -> String {
        if !context.state.partialPreview.isEmpty {
            return context.state.partialPreview
        }
        switch context.state.phase {
        case .ready:
            return "Flow Session warm on \(context.attributes.serverLabel)"
        case .listening:
            return "Listening · Streaming Danglish to \(context.attributes.serverLabel)…"
        case .processing:
            return "Finalizing transcript on \(context.attributes.serverLabel)…"
        }
    }

    private func formattedClock(_ seconds: Int) -> String {
        String(format: "%d:%02d", seconds / 60, seconds % 60)
    }
}
