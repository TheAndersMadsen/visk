import Foundation
import UIKit
import WebKit

@MainActor
public protocol WKAudioBridgeDelegate: AnyObject {
    func audioBridgeDidStartCapture()
    func audioBridgeDidProducePCMChunk(_ pcm16LE: Data, rms: Float)
    func audioBridgeDidFail(reason: String)
}

private final class WeakScriptMessageHandler: NSObject, WKScriptMessageHandler {
    weak var target: WKAudioBridge?

    init(target: WKAudioBridge) {
        self.target = target
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        target?.handleScriptMessage(message)
    }
}

/// Engine A: Zero-App-Switch In-Keyboard Mic Capture via hidden 1x1 WKWebView
/// - Primary: AudioWorkletNode loaded via `data:application/javascript;base64,...`
/// - Fallback: `ScriptProcessorNode(2048, 1, 1)` with silent `GainNode(0)`
/// - Same Float32 DSP chain as `ViskWhisperPreconditioner` BEFORE Int16 quantization in BOTH paths:
///   normal mode: DC blocker -> sinc resampler to 16 kHz, no gain;
///   Whisper Mode: 90 Hz HPF -> sinc resampler -> lookahead `tanh` limiter -> noise-gated AGC (+30 dB)
///   -> rounded + TPDF-dithered Int16 LE
/// - Swift Watchdog: 1.5 s first-PCM-frame watchdog guarantees fast fallback to Engine B (Flow Session).
@MainActor
public final class WKAudioBridge: NSObject {
    public weak var delegate: WKAudioBridgeDelegate?

    private weak var hostView: UIView?
    private var webView: WKWebView?
    private var isPageLoaded = false
    private var pendingStart = false
    private var activeWhisperMode = false
    private var heartbeatTimer: Timer?
    private var firstFrameWatchdog: Timer?
    private var isCapturing = false
    private var hasReceivedFirstChunk = false
    private var captureGeneration: UInt64 = 0

    private static let handlerName = "viskAudio"
    private static let baseURL = URL(string: "https://visk.invalid/")!
    private static let firstFrameTimeoutSeconds: TimeInterval = 1.5

    public init(hostView: UIView) {
        self.hostView = hostView
        super.init()
    }

    public func prewarm() {
        ensureWebViewLoaded()
    }

    public func startCapture(whisperMode: Bool = false) {
        captureGeneration &+= 1
        let gen = captureGeneration
        activeWhisperMode = whisperMode
        hasReceivedFirstChunk = false
        isCapturing = true
        startFirstFrameWatchdog(generation: gen)

        ensureWebViewLoaded()
        guard webView != nil else {
            failCapture(reason: "Inline audio host view unavailable", generation: gen)
            return
        }

        if isPageLoaded {
            evaluateStartJS(generation: gen, whisperMode: whisperMode)
        } else {
            pendingStart = true
        }
    }

    public func stopCapture() {
        captureGeneration &+= 1
        pendingStart = false
        isCapturing = false
        hasReceivedFirstChunk = false
        invalidateTimers()
        webView?.evaluateJavaScript(
            "if (typeof window.__viskStop === 'function') { window.__viskStop(); } true;",
            completionHandler: nil
        )
    }

    public func teardown() {
        stopCapture()
        destroyWebView()
    }

    private func destroyWebView() {
        webView?.navigationDelegate = nil
        webView?.uiDelegate = nil
        webView?.configuration.userContentController.removeScriptMessageHandler(forName: Self.handlerName)
        webView?.removeFromSuperview()
        webView = nil
        isPageLoaded = false
    }

    private func ensureWebViewLoaded() {
        guard webView == nil, let hostView else { return }

        let userContent = WKUserContentController()
        userContent.add(WeakScriptMessageHandler(target: self), name: Self.handlerName)

        let config = WKWebViewConfiguration()
        config.userContentController = userContent
        config.allowsInlineMediaPlayback = true
        config.mediaTypesRequiringUserActionForPlayback = []
        config.websiteDataStore = .nonPersistent()

        let wv = WKWebView(frame: CGRect(x: 0, y: 0, width: 1, height: 1), configuration: config)
        wv.alpha = 0.01
        wv.isUserInteractionEnabled = false
        wv.isOpaque = false
        wv.backgroundColor = .clear
        wv.uiDelegate = self
        wv.navigationDelegate = self
        hostView.addSubview(wv)
        self.webView = wv
        self.isPageLoaded = false

        wv.loadHTMLString(Self.bridgeHTML, baseURL: Self.baseURL)
    }

    private func evaluateStartJS(generation: UInt64, whisperMode: Bool) {
        guard isCapturing, generation == captureGeneration else { return }
        startHeartbeatTimer(generation: generation)

        // IMPORTANT: `window.__viskStart` is an `async function` returning a Promise.
        // Wrapping with `void` and returning a primitive Boolean ensures WKWebView.evaluateJavaScript
        // NEVER throws `WKError.javaScriptResultTypeIsUnsupported` (Code 5)!
        let flag = whisperMode ? "true" : "false"
        let js = "if (typeof window.__viskStart === 'function') { void window.__viskStart(\(flag)); true; } else { false; }"
        Task { [weak self] in
            guard let self, self.isCapturing, generation == self.captureGeneration, let webView = self.webView else {
                return
            }
            do {
                let result = try await webView.evaluateJavaScript(js)
                guard self.isCapturing, generation == self.captureGeneration else { return }
                if let started = result as? Bool, !started {
                    self.failCapture(reason: "Inline audio bridge script not ready", generation: generation)
                }
            } catch {
                self.failCapture(reason: error.localizedDescription, generation: generation)
            }
        }
    }

    private func startFirstFrameWatchdog(generation: UInt64) {
        firstFrameWatchdog?.invalidate()
        firstFrameWatchdog = Timer.scheduledTimer(withTimeInterval: Self.firstFrameTimeoutSeconds, repeats: false) { [weak self] _ in
            Task { @MainActor in
                guard let self,
                      self.isCapturing,
                      generation == self.captureGeneration,
                      !self.hasReceivedFirstChunk else {
                    return
                }
                self.failCapture(
                    reason: "No inline microphone frames within 1.5s",
                    generation: generation
                )
            }
        }
    }

    private func startHeartbeatTimer(generation: UInt64) {
        heartbeatTimer?.invalidate()
        heartbeatTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.isCapturing, generation == self.captureGeneration else { return }
                _ = try? await self.webView?.evaluateJavaScript(
                    "if (typeof window.__viskHeartbeat === 'function') { window.__viskHeartbeat(); } true;"
                )
            }
        }
    }

    private func invalidateTimers() {
        heartbeatTimer?.invalidate()
        heartbeatTimer = nil
        firstFrameWatchdog?.invalidate()
        firstFrameWatchdog = nil
    }

    private func failCapture(reason: String, generation: UInt64? = nil) {
        if let generation, generation != captureGeneration { return }
        guard isCapturing || pendingStart else { return }
        stopCapture()
        delegate?.audioBridgeDidFail(reason: reason)
    }

    fileprivate func handleScriptMessage(_ message: WKScriptMessage) {
        guard let body = message.body as? [String: Any],
              let event = body["event"] as? String else { return }

        switch event {
        case "started":
            guard isCapturing else { return }
            delegate?.audioBridgeDidStartCapture()
        case "chunk":
            guard isCapturing,
                  let b64 = body["pcm"] as? String,
                  let data = Data(base64Encoded: b64),
                  !data.isEmpty else { return }
            if !hasReceivedFirstChunk {
                hasReceivedFirstChunk = true
                firstFrameWatchdog?.invalidate()
                firstFrameWatchdog = nil
            }
            let rms = Float((body["rms"] as? Double) ?? 0.0)
            delegate?.audioBridgeDidProducePCMChunk(data, rms: rms)
        case "error":
            let reason = (body["message"] as? String) ?? "Microphone capture unavailable"
            failCapture(reason: reason)
        default:
            break
        }
    }

    // Inline WebAudio capture HTML with the same Float32 preconditioner as Swift (`ViskWhisperPreconditioner`) in BOTH
    // AudioWorklet and ScriptProcessorNode:
    // 1. Normal mode: 20 Hz DC blocker -> Kaiser-windowed sinc resampler to 16 kHz, no gain
    // 2. Whisper Mode: 90 Hz 4th-order HPF -> sinc resampler -> 5 ms lookahead tanh limiter -> noise-gated AGC (+30 dB)
    // 3. Rounded + TPDF-dithered Float32 -> Int16 quantization
    // 4. Output RMS fed back for the waveform visualization
    // 5. Silent GainNode(0) before `audioCtx.destination` -> ZERO speaker echo/feedback
    private static let bridgeHTML: String = """
    <!doctype html>
    <html><head><meta charset="utf-8"></head><body>
    <script>
    (function() {
      const post = (obj) => {
        try { window.webkit.messageHandlers.viskAudio.postMessage(obj); } catch (_) {}
      };

      const dspCoreSource = `
        function makeBiquadHPF(fc, fs, q) {
          const w = 2 * Math.PI * Math.min(fc, fs * 0.45) / fs;
          const s = Math.sin(w), c = Math.cos(w), a = s / (2 * q), a0 = 1 + a;
          const b0 = ((1 + c) * 0.5) / a0;
          return { b0, b1: -(1 + c) / a0, b2: b0, a1: (-2 * c) / a0, a2: (1 - a) / a0, z1: 0, z2: 0 };
        }
        function stepBiquad(f, x) {
          const y = f.b0 * x + f.z1;
          f.z1 = f.b1 * x - f.a1 * y + f.z2;
          f.z2 = f.b2 * x - f.a2 * y;
          return y;
        }
        function softKneeTanhLimit(x) {
          const ceiling = 0.50118723; // -6 dBFS
          const knee = 0.32577170;    // 0.65 * ceiling
          const ax = x < 0 ? -x : x;
          if (ax <= knee) return x;
          const hr = ceiling - knee;
          const lim = knee + hr * Math.tanh((ax - knee) / hr);
          return x >= 0 ? lim : -lim;
        }
        function besselI0(x) {
          let sum = 1, term = 1;
          for (let k = 1; k < 64; k++) {
            const h = x / (2 * k);
            term *= h * h;
            sum += term;
            if (term < sum * 1e-12) break;
          }
          return sum;
        }
        // Kaiser-windowed sinc resampler (bandlimited interpolation), same design as ViskSincResampler in Swift.
        // At 16 kHz output the passband reaches about 7.4 kHz and the stopband (about -70 dB) starts near 8.2 kHz.
        class SincResampler {
          constructor(inRate, outRate) {
            this.step = inRate / outRate;
            this.unity = Math.abs(this.step - 1) < 1e-6;
            const fc = 0.485 * Math.min(1, outRate / inRate); // cutoff, cycles per input sample
            this.hw = Math.ceil(20.7 / fc);                   // kernel half-width, input samples
            this.res = 64;                                    // table points per input sample
            const beta = 6.76, i0b = besselI0(beta), n = this.hw * this.res + 2;
            this.table = new Float32Array(n);
            for (let k = 0; k < n; k++) {
              const x = k / this.res;
              if (x >= this.hw) break;
              const u = x / this.hw, arg = 2 * fc * x;
              const sinc = arg === 0 ? 1 : Math.sin(Math.PI * arg) / (Math.PI * arg);
              this.table[k] = 2 * fc * sinc * besselI0(beta * Math.sqrt(1 - u * u)) / i0b;
            }
            // Integer ratios (48 -> 16 kHz): one fixed polyphase kernel, no table interpolation
            this.kernel = null;
            if (!this.unity && Number.isInteger(this.step)) {
              const k = new Float32Array(2 * this.hw + 1);
              let sum = 0;
              for (let i = -this.hw; i <= this.hw; i++) { k[i + this.hw] = this.table[Math.abs(i) * this.res]; sum += k[i + this.hw]; }
              if (sum > 0) for (let i = 0; i < k.length; i++) k[i] /= sum;
              this.kernel = k;
            }
            this.buf = new Float32Array(8192);
            this.len = this.hw; // starts with hw samples of silent history
            this.t = this.hw;   // input position of the next output sample
          }
          push(input, n, emit) {
            if (this.unity) {
              for (let i = 0; i < n; i++) emit(input[i]);
              return;
            }
            if (this.len + n > this.buf.length) {
              const grown = new Float32Array(2 * (this.len + n));
              grown.set(this.buf.subarray(0, this.len));
              this.buf = grown;
            }
            const buf = this.buf;
            for (let i = 0; i < n; i++) buf[this.len++] = input[i];
            const hw = this.hw, res = this.res, tab = this.table, last = this.len - 1, step = this.step;
            let t = this.t;
            const ker = this.kernel;
            if (ker) {
              const taps = ker.length;
              while (t + hw <= last) {
                const base = t - hw;
                let acc = 0;
                for (let i = 0; i < taps; i++) acc += ker[i] * buf[base + i];
                emit(acc);
                t += step;
              }
            }
            while (!ker && t + hw <= last) {
              const j1 = Math.floor(t + hw);
              let acc = 0, wsum = 0;
              for (let j = Math.ceil(t - hw); j <= j1; j++) {
                const d = (j > t ? j - t : t - j) * res;
                const k = d | 0;
                const w = tab[k] + (tab[k + 1] - tab[k]) * (d - k);
                acc += w * buf[j];
                wsum += w;
              }
              emit(wsum > 0 ? acc / wsum : 0);
              t += step;
            }
            const drop = Math.floor(t - hw);
            if (drop > 0) {
              buf.copyWithin(0, drop, this.len);
              this.len -= drop;
              t -= drop;
            }
            this.t = t;
          }
        }
        // Normal mode keeps speech clean for Whisper: 20 Hz DC blocker and sinc resampler, no gain (any time-varying
        // gain measurably hurt accuracy, and quiet unprocessed audio transcribes as well as loud).
        // Whisper Mode keeps its 90 Hz HPF, 5 ms lookahead limiter and fast noise-gated AGC (up to +30 dB).
        class ViskFloat32Preconditioner {
          constructor(inRate, whisperMode, onChunk) {
            this.inRate = Math.max(8000, inRate || 48000);
            this.whisperMode = !!whisperMode;
            this.onChunk = onChunk;
            this.resampler = new SincResampler(this.inRate, 16000);
            this.emit16k = (s) => this.push16kSample(s);

            // Whisper Mode: 90 Hz 4th-order Butterworth HPF. Normal mode: one-pole DC blocker.
            this.hpf1 = makeBiquadHPF(90, this.inRate, 0.541196100146197);
            this.hpf2 = makeBiquadHPF(90, this.inRate, 1.3065629648763766);
            this.dcR = 1 - 2 * Math.PI * 20 / this.inRate;
            this.dcX = 0;
            this.dcY = 0;

            // 5 ms lookahead transient limiter (80 samples @ 16 kHz), Whisper Mode
            this.laLen = 80;
            this.laDelay = new Float32Array(this.laLen);
            this.laAbs = new Float32Array(this.laLen);
            this.laIdx = 0;
            this.laPeakEnv = 0;
            this.laGainEnv = 1;
            this.laRel = Math.exp(-1 / (0.025 * 16000));
            this.laAtk = Math.exp(-1 / (0.0015 * 16000));

            // 10 ms noise-gated AGC frames (Whisper Mode)
            this.agcLen = 160;
            this.agcBuf = new Float32Array(this.agcLen);
            this.agcPos = 0;
            this.noiseFloor = 0.0005;
            this.curGain = 1.0;
            this.hangover = 100;

            // 80 ms PCM16 LE output chunk (1280 samples = 2560 bytes)
            this.chunkSamples = 1280;
            this.outBuf = new Int16Array(this.chunkSamples);
            this.outPos = 0;
            this.postSumSq = 0;
            this.postCount = 0;
            this.filtered = new Float32Array(2048);
          }

          pushInput(ch) {
            const n = ch.length;
            if (n === 0) return;
            if (this.filtered.length < n) this.filtered = new Float32Array(n);
            const f = this.filtered;
            if (this.whisperMode) {
              for (let i = 0; i < n; i++) {
                let s = ch[i];
                if (!Number.isFinite(s)) s = 0;
                f[i] = stepBiquad(this.hpf2, stepBiquad(this.hpf1, s));
              }
            } else {
              const r = this.dcR;
              let x1 = this.dcX, y1 = this.dcY;
              for (let i = 0; i < n; i++) {
                let s = ch[i];
                if (!Number.isFinite(s)) s = 0;
                const y = s - x1 + r * y1;
                x1 = s;
                y1 = y;
                f[i] = y;
              }
              this.dcX = x1;
              this.dcY = y1;
            }
            this.resampler.push(f, n, this.emit16k);
          }

          push16kSample(incoming) {
            if (!this.whisperMode) {
              this.emitSample(incoming);
              return;
            }
            const delayed = this.laDelay[this.laIdx];
            this.laDelay[this.laIdx] = incoming;
            this.laAbs[this.laIdx] = incoming < 0 ? -incoming : incoming;
            this.laIdx = (this.laIdx + 1) % this.laLen;

            let winPeak = 0;
            for (let i = 0; i < this.laLen; i++) {
              const a = this.laAbs[i];
              if (a > winPeak) winPeak = a;
            }
            if (winPeak > this.laPeakEnv) {
              this.laPeakEnv = winPeak;
            } else {
              this.laPeakEnv = this.laRel * this.laPeakEnv + (1 - this.laRel) * winPeak;
            }
            const ceiling = 0.50118723;
            const tgtLim = this.laPeakEnv > ceiling ? (ceiling / this.laPeakEnv) : 1.0;
            const c = tgtLim < this.laGainEnv ? this.laAtk : this.laRel;
            this.laGainEnv = c * this.laGainEnv + (1 - c) * tgtLim;

            const preLimited = softKneeTanhLimit(delayed * this.laGainEnv);
            this.agcBuf[this.agcPos++] = preLimited;
            if (this.agcPos >= this.agcLen) {
              this.processAGCFrame();
              this.agcPos = 0;
            }
          }

          trackNoiseFloor(rms) {
            if (rms < this.noiseFloor) {
              this.noiseFloor = this.noiseFloor * 0.85 + rms * 0.15;
            } else if (rms < this.noiseFloor * 2.2) {
              this.noiseFloor = this.noiseFloor * 0.996 + rms * 0.004;
            }
            this.noiseFloor = Math.max(0.0001, Math.min(0.015, this.noiseFloor));
          }

          processAGCFrame() {
            let r0 = 0, r1 = 0, r2 = 0, r3 = 0;
            for (let i = 0; i < 40; i++) { const s = this.agcBuf[i]; r0 += s * s; }
            for (let i = 40; i < 80; i++) { const s = this.agcBuf[i]; r1 += s * s; }
            for (let i = 80; i < 120; i++) { const s = this.agcBuf[i]; r2 += s * s; }
            for (let i = 120; i < 160; i++) { const s = this.agcBuf[i]; r3 += s * s; }
            let a = Math.sqrt(r0 * 0.025), b = Math.sqrt(r1 * 0.025), c = Math.sqrt(r2 * 0.025), d = Math.sqrt(r3 * 0.025);
            let t;
            if (a > b) { t = a; a = b; b = t; }
            if (c > d) { t = c; c = d; d = t; }
            if (a > c) { t = a; a = c; c = t; }
            if (b > d) { t = b; b = d; d = t; }
            if (b > c) { t = b; b = c; c = t; }
            const robustRMS = b;
            this.trackNoiseFloor(robustRMS);

            const gate = Math.max(0.00141, this.noiseFloor * 1.8);
            const maxGain = 31.622776; // +30 dB
            const minGain = 0.25118864;
            const targetRMS = 0.12589254; // -18 dBFS
            const startGain = this.curGain;
            if (robustRMS >= gate) {
              this.hangover = 0;
              const desired = Math.max(minGain, Math.min(maxGain, targetRMS / Math.max(robustRMS, 1e-6)));
              const alpha = desired > this.curGain ? 0.22 : 0.28;
              this.curGain += (desired - this.curGain) * alpha;
            } else {
              this.hangover++;
              if (this.hangover > 30) {
                this.curGain += (1.0 - this.curGain) * 0.08;
              }
            }
            this.curGain = Math.max(minGain, Math.min(maxGain, this.curGain));
            const step = (this.curGain - startGain) / this.agcLen;
            for (let i = 0; i < this.agcLen; i++) {
              this.emitSample(softKneeTanhLimit(this.agcBuf[i] * (startGain + step * i)));
            }
          }

          emitSample(y) {
            this.postSumSq += y * y;
            this.postCount++;
            const clamped = y > 1 ? 1 : (y < -1 ? -1 : y);
            // Rounded + TPDF-dithered Float32 -> Int16
            const dither = Math.random() - Math.random();
            this.outBuf[this.outPos++] = Math.max(-32768, Math.min(32767, Math.round(clamped * 32767 + dither)));
            if (this.outPos >= this.chunkSamples) {
              const postRMS = this.postCount > 0 ? Math.sqrt(this.postSumSq / this.postCount) : 0;
              const copy = new Int16Array(this.outBuf);
              this.onChunk(copy.buffer, postRMS);
              this.outPos = 0;
              this.postSumSq = 0;
              this.postCount = 0;
            }
          }
        }
      `;

      // Instantiate DSP core cleanly in main window scope for ScriptProcessorNode fallback too
      const MainThreadPreconditioner = (new Function(dspCoreSource + '; return ViskFloat32Preconditioner;'))();

      const workletCode = dspCoreSource + `
        class ViskPCMProcessor extends AudioWorkletProcessor {
          constructor(options) {
            super();
            const wm = !!(options && options.processorOptions && options.processorOptions.whisperMode);
            this.dsp = new ViskFloat32Preconditioner(sampleRate || 48000, wm, (buf, rms) => {
              this.port.postMessage({ pcm: buf, rms: rms }, [buf]);
            });
          }
          process(inputs) {
            const input = inputs[0];
            if (!input || !input[0] || input[0].length === 0) return true;
            this.dsp.pushInput(input[0]);
            return true;
          }
        }
        registerProcessor('visk-pcm-processor', ViskPCMProcessor);
      `;

      let audioCtx = null;
      let mediaStream = null;
      let sourceNode = null;
      let workletNode = null;
      let scriptNode = null;
      let silentGain = null;
      let missedHeartbeats = 0;
      let watchdog = null;
      let activeRunId = 0;

      function toBase64(arrayBuffer) {
        const bytes = new Uint8Array(arrayBuffer);
        const parts = [];
        const stride = 1024;
        for (let i = 0; i < bytes.byteLength; i += stride) {
          const end = Math.min(i + stride, bytes.byteLength);
          parts.push(String.fromCharCode.apply(null, bytes.subarray(i, end)));
        }
        return btoa(parts.join(''));
      }

      window.__viskHeartbeat = function() {
        missedHeartbeats = 0;
      };

      window.__viskStop = function() {
        activeRunId++;
        if (watchdog) { clearInterval(watchdog); watchdog = null; }
        if (workletNode) {
          try { workletNode.port.onmessage = null; workletNode.disconnect(); } catch (_) {}
          workletNode = null;
        }
        if (scriptNode) {
          try { scriptNode.onaudioprocess = null; scriptNode.disconnect(); } catch (_) {}
          scriptNode = null;
        }
        if (sourceNode) {
          try { sourceNode.disconnect(); } catch (_) {}
          sourceNode = null;
        }
        if (silentGain) {
          try { silentGain.disconnect(); } catch (_) {}
          silentGain = null;
        }
        if (mediaStream) {
          try {
            mediaStream.getTracks().forEach(t => {
              try { t.onended = null; t.stop(); } catch (_) {}
            });
          } catch (_) {}
          mediaStream = null;
        }
        if (audioCtx) {
          try { audioCtx.close(); } catch (_) {}
          audioCtx = null;
        }
      };

      function attachScriptProcessor(ctx, source, sink, runId, whisperMode) {
        const dsp = new MainThreadPreconditioner(ctx.sampleRate || 48000, whisperMode, (buf, rms) => {
          if (runId !== activeRunId) return;
          post({ event: 'chunk', pcm: toBase64(buf), rms: rms });
        });

        scriptNode = ctx.createScriptProcessor(2048, 1, 1);
        scriptNode.onaudioprocess = (ev) => {
          if (runId !== activeRunId) return;
          const ch = ev.inputBuffer.getChannelData(0);
          if (ev.outputBuffer && ev.outputBuffer.numberOfChannels > 0) {
            ev.outputBuffer.getChannelData(0).fill(0);
          }
          if (!ch || ch.length === 0) return;
          dsp.pushInput(ch);
        };

        source.connect(scriptNode);
        scriptNode.connect(sink);
      }

      window.__viskStart = async function(whisperMode) {
        window.__viskStop();
        const runId = activeRunId;
        const wm = !!whisperMode;
        try {
          if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            post({ event: 'error', message: 'WebAudio mic unavailable' });
            return;
          }

          // Primary request: raw mono capture with VPIO / noiseSuppression / AGC disabled so whispers are NEVER gated!
          // Fallback drops `channelCount` FIRST while preserving echoCancellation/noiseSuppression/autoGainControl = false!
          try {
            mediaStream = await navigator.mediaDevices.getUserMedia({
              audio: {
                channelCount: 1,
                echoCancellation: false,
                noiseSuppression: false,
                autoGainControl: false
              },
              video: false
            });
          } catch (_) {
            mediaStream = await navigator.mediaDevices.getUserMedia({
              audio: {
                echoCancellation: false,
                noiseSuppression: false,
                autoGainControl: false
              },
              video: false
            });
          }

          if (runId !== activeRunId) {
            window.__viskStop();
            return;
          }

          const audioTrack = mediaStream.getAudioTracks()[0];
          if (audioTrack) {
            audioTrack.onended = () => {
              if (runId === activeRunId) {
                window.__viskStop();
                post({ event: 'error', message: 'Microphone stream interrupted' });
              }
            };
          }

          const AC = window.AudioContext || window.webkitAudioContext;
          if (!AC) {
            window.__viskStop();
            post({ event: 'error', message: 'AudioContext unavailable' });
            return;
          }
          audioCtx = new AC();
          if (audioCtx.state === 'suspended') {
            await audioCtx.resume();
          }
          if (runId !== activeRunId) {
            window.__viskStop();
            return;
          }

          sourceNode = audioCtx.createMediaStreamSource(mediaStream);
          silentGain = audioCtx.createGain();
          silentGain.gain.value = 0;
          silentGain.connect(audioCtx.destination);

          let mode = 'scriptProcessor';
          if (audioCtx.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
            try {
              const workletDataURL = 'data:application/javascript;base64,' + btoa(workletCode);
              await audioCtx.audioWorklet.addModule(workletDataURL);
              if (runId !== activeRunId) {
                window.__viskStop();
                return;
              }
              workletNode = new AudioWorkletNode(audioCtx, 'visk-pcm-processor', {
                processorOptions: { whisperMode: wm }
              });
              workletNode.port.onmessage = (ev) => {
                if (runId !== activeRunId) return;
                post({ event: 'chunk', pcm: toBase64(ev.data.pcm), rms: ev.data.rms });
              };
              sourceNode.connect(workletNode);
              workletNode.connect(silentGain);
              mode = 'audioWorklet';
            } catch (_) {
              if (workletNode) {
                try { workletNode.port.onmessage = null; workletNode.disconnect(); } catch (_) {}
                workletNode = null;
              }
              attachScriptProcessor(audioCtx, sourceNode, silentGain, runId, wm);
            }
          } else {
            attachScriptProcessor(audioCtx, sourceNode, silentGain, runId, wm);
          }

          missedHeartbeats = 0;
          watchdog = setInterval(() => {
            missedHeartbeats++;
            if (missedHeartbeats >= 3) {
              window.__viskStop();
            }
          }, 1000);

          post({ event: 'started', mode: mode, whisperMode: wm });
        } catch (err) {
          window.__viskStop();
          post({ event: 'error', message: (err && err.message) ? err.message : 'Mic capture failed' });
        }
      };
    })();
    </script>
    </body></html>
    """
}

extension WKAudioBridge: WKNavigationDelegate {
    public func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard webView === self.webView else { return }
        isPageLoaded = true
        if pendingStart {
            pendingStart = false
            evaluateStartJS(generation: captureGeneration, whisperMode: activeWhisperMode)
        }
    }

    public func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        guard webView === self.webView else { return }
        let shouldNotify = isCapturing || pendingStart
        destroyWebView()
        if shouldNotify {
            failCapture(reason: "Inline audio WebView load failed: \(error.localizedDescription)")
        }
    }

    public func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        guard webView === self.webView else { return }
        let shouldNotify = isCapturing || pendingStart
        destroyWebView()
        if shouldNotify {
            failCapture(reason: "Inline audio WebView navigation failed: \(error.localizedDescription)")
        }
    }

    public func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        guard webView === self.webView else { return }
        let shouldNotify = isCapturing || pendingStart
        destroyWebView()
        if shouldNotify {
            failCapture(reason: "Inline audio WebKit process terminated")
        }
    }
}

extension WKAudioBridge: WKUIDelegate {
    public func webView(
        _ webView: WKWebView,
        requestMediaCapturePermissionFor origin: WKSecurityOrigin,
        initiatedByFrame frame: WKFrameInfo,
        type: WKMediaCaptureType,
        decisionHandler: @escaping @MainActor (WKPermissionDecision) -> Void
    ) {
        if type == .microphone {
            decisionHandler(.grant)
        } else {
            decisionHandler(.deny)
        }
    }
}
