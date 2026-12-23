import AppKit
import Foundation
import Darwin

private let base = URL(string: "http://127.0.0.1:17866/")!

// Never follow a redirect on either the health check or the shutdown request.
private final class LocalHTTP: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    static func session() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.connectionProxyDictionary = [:]
        config.httpShouldSetCookies = false
        config.urlCredentialStorage = nil
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.timeoutIntervalForRequest = 2
        config.timeoutIntervalForResource = 4
        return URLSession(configuration: config, delegate: LocalHTTP(), delegateQueue: nil)
    }
}

private struct State: Decodable {
    let app: String
    let pid: Int32?
}

private enum Problem: LocalizedError {
    case occupied, missing, exited, slow, busy, unconfirmed, browser
    var errorDescription: String? {
        switch self {
        case .occupied: return "本机端口 17866 已被其他程序占用。请先关闭占用该端口的程序，再打开拾音。"
        case .missing: return "应用内缺少运行环境或工作台文件，请重新安装完整版拾音。"
        case .exited: return "工作台未能启动。请检查「应用程序支持」中拾音的 logs/studio.log 文件。"
        case .slow: return "工作台尚未就绪。请稍后在菜单栏中选择「打开拾音」重试。"
        case .busy: return "仍有任务正在处理。请等待完成，或先在工作台中取消任务，然后再安全退出。"
        case .unconfirmed: return "暂时无法确认工作台可以安全关闭。请稍后重试，拾音会保留正在进行的任务。"
        case .browser: return "工作台已启动。请在浏览器打开 \(base.absoluteString)"
        }
    }
}

@MainActor
private final class Launcher: NSObject, NSApplicationDelegate {
    private let http = LocalHTTP.session()
    private let silent = CommandLine.arguments.contains("--no-browser")
    private let root = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/拾音", isDirectory: true)
    private var data: URL { root.appendingPathComponent("data", isDirectory: true) }
    private var item: NSStatusItem!
    private let status = NSMenuItem(title: "正在启动拾音…", action: nil, keyEquivalent: "")
    private var signals: [DispatchSourceSignal] = []
    private var child: Process?
    private var connecting = false
    private var stopping = false
    private var ready = false
    private var destination = ""

    func applicationDidFinishLaunching(_ notification: Notification) {
        umask(0o077)
        let menu = NSMenu()
        menu.addItem(status)
        menu.addItem(.separator())
        func entry(_ title: String, _ icon: String, _ action: Selector, _ key: String = "") {
            let row = NSMenuItem(title: title, action: action, keyEquivalent: key)
            row.target = self
            row.image = NSImage(systemSymbolName: icon, accessibilityDescription: title)
            menu.addItem(row)
        }
        entry("打开拾音", "waveform", #selector(openHome), "o")
        entry("我的声音", "mic", #selector(openVoices))
        entry("作品库", "music.note.list", #selector(openLibrary))
        menu.addItem(.separator())
        entry("打开数据文件夹", "folder", #selector(openData))
        menu.addItem(.separator())
        entry("安全退出", "power", #selector(quit), "q")
        item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        let icon = NSImage(systemSymbolName: "waveform", accessibilityDescription: "拾音")
        icon?.isTemplate = true
        item.button?.image = icon
        item.button?.toolTip = "拾音"
        item.menu = menu

        for sig in [SIGTERM, SIGINT] {
            signal(sig, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            source.setEventHandler { [weak self] in self?.quit() }
            source.resume()
            signals.append(source)
        }
        openHome()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        openHome()
        return true
    }

    @objc private func openHome() { open("") }
    @objc private func openVoices() { open("#voices") }
    @objc private func openLibrary() { open("#library") }
    @objc private func quit() { NSApp.terminate(nil) }

    @objc private func openData() {
        do {
            try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
            NSWorkspace.shared.open(data)
        } catch { report("无法打开数据文件夹", error) }
    }

    private func report(_ title: String, _ error: Error) {
        let detail = error.localizedDescription
        if silent {
            FileHandle.standardError.write(Data("\(title) · \(detail)\n".utf8))
            return
        }
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = detail
        alert.addButton(withTitle: "知道了")
        NSApp.activate()
        alert.runModal()
    }

    private func service() async throws -> State? {
        do {
            let (body, response) = try await http.data(from: base.appendingPathComponent("api/state"))
            guard (response as? HTTPURLResponse)?.statusCode == 200,
                  let state = try? JSONDecoder().decode(State.self, from: body),
                  state.app == "singing-studio" else { throw Problem.occupied }
            return state
        } catch URLError.cannotConnectToHost {
            return nil
        }
    }

    private func open(_ page: String) {
        guard !stopping else { return }
        destination = page
        guard !connecting else { return }
        connecting = true
        Task {
            defer { connecting = false }
            do {
                try await connect()
                guard !stopping else { return }
                ready = true
                status.title = child == nil ? "已连接现有工作台" : "拾音 · 本机运行中"
                if silent {
                    FileHandle.standardError.write(Data("\(status.title)\n".utf8))
                } else if !NSWorkspace.shared.open(URL(string: base.absoluteString + destination)!) {
                    throw Problem.browser
                }
            } catch {
                guard !stopping else { return }
                if !ready { status.title = "工作台未就绪 · 点按打开重试" }
                report("拾音", error)
                if silent && child == nil { NSApp.terminate(nil) }
            }
        }
    }

    private func connect() async throws {
        // Reuse a healthy existing service, but never claim its ownership.
        if let current = try await service() {
            if let process = child, current.pid != process.processIdentifier {
                throw Problem.occupied
            }
            return
        }
        guard !stopping else { return }
        ready = false
        status.title = "正在启动拾音…"
        if child == nil { try launch() }
        let deadline = ProcessInfo.processInfo.systemUptime + 90
        while ProcessInfo.processInfo.systemUptime < deadline {
            try await Task.sleep(nanoseconds: 250_000_000)
            guard !stopping else { return }
            if let state = try await service() {
                // A second instance may have bound the port between the check and launch.
                if let process = child, process.isRunning {
                    if state.pid == process.processIdentifier { return }
                    continue
                }
                child = nil
                return
            }
            guard child?.isRunning == true else { throw Problem.exited }
        }
        throw Problem.slow
    }

    private func launch() throws {
        let fm = FileManager.default
        guard let resources = Bundle.main.resourceURL else { throw Problem.missing }
        let python = resources.appendingPathComponent("python/bin/python3.12")
        let studio = resources.appendingPathComponent("studio", isDirectory: true)
        let script = studio.appendingPathComponent("studio.py")
        guard fm.isExecutableFile(atPath: python.path), fm.isReadableFile(atPath: script.path)
            else { throw Problem.missing }
        let cache = root.appendingPathComponent("cache", isDirectory: true)
        let logs = root.appendingPathComponent("logs", isDirectory: true)
        let temp = root.appendingPathComponent("tmp", isDirectory: true)
        for dir in [data, cache, logs, temp] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true,
                                   attributes: [.posixPermissions: 0o700])
        }
        let log = logs.appendingPathComponent("studio.log")
        if !fm.fileExists(atPath: log.path) {
            fm.createFile(atPath: log.path, contents: nil, attributes: [.posixPermissions: 0o600])
        }
        let output = try FileHandle(forWritingTo: log)
        defer { try? output.close() }
        try output.seekToEnd()
        try output.write(contentsOf: Data("\n[\(Date())] 拾音启动\n".utf8))

        let process = Process()
        process.executableURL = python
        process.currentDirectoryURL = studio
        process.arguments = ["-B", "-s", "-u", "-X", "utf8", script.path]
        // Build a clean environment. In particular no activated venv, PYTHONPATH,
        // DYLD overrides, proxy settings or account credentials are inherited.
        var environment = [
            "HOME": fm.homeDirectoryForCurrentUser.path, "USER": NSUserName(),
            "PATH": python.deletingLastPathComponent().path + ":/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": "en_US.UTF-8", "TMPDIR": temp.path + "/", "XDG_CACHE_HOME": cache.path,
            "HF_HOME": cache.appendingPathComponent("huggingface").path,
            "TORCH_HOME": cache.appendingPathComponent("torch").path,
            "SHIYIN_DATA_DIR": data.path, "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTORCH_ENABLE_MPS_FALLBACK": "1", "OMP_NUM_THREADS": "6"
        ]
        for key in ["SHIYIN_DEVICE", "SHIYIN_RVC_DEVICE", "SHIYIN_RVC_BATCH_SIZE",
                    "SHIYIN_SOULX_DEVICE", "SHIYIN_SEPARATION_DEVICE"] {
            environment[key] = ProcessInfo.processInfo.environment[key]
        }
        process.environment = environment
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = output
        process.standardError = output
        process.terminationHandler = { [weak self] completed in
            Task { @MainActor in self?.finished(completed) }
        }
        try process.run()
        child = process
    }

    private func finished(_ process: Process) {
        guard process === child else { return }
        child = nil
        if stopping {
            NSApp.terminate(nil)
        } else if ready || !connecting {
            // The browser's own Exit button stops the managed service too.
            if process.terminationStatus != 0 { report("拾音已停止", Problem.exited) }
            NSApp.terminate(nil)
        }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let process = child, process.isRunning else { return .terminateNow }
        if stopping { return .terminateCancel }
        stopping = true
        status.title = "正在安全退出…"
        Task {
            do {
                try await requestShutdown(process)
            } catch {
                guard child === process, process.isRunning else { return }
                stopping = false
                status.title = "拾音 · 本机运行中"
                report("暂时无法退出拾音", error)
            }
        }
        // Keep the regular AppKit run loop active while awaiting the HTTP
        // response. The child termination handler reissues quit after reaping.
        return .terminateCancel
    }

    private func requestShutdown(_ process: Process) async throws {
        // Only this process's verified instance is allowed to receive POST /api/exit.
        for _ in 0..<40 {
            guard process === child, process.isRunning else { return }
            if let state = try await service() {
                guard process === child, process.isRunning, state.pid == process.processIdentifier
                    else { throw Problem.unconfirmed }
                var request = URLRequest(url: base.appendingPathComponent("api/exit"))
                request.httpMethod = "POST"
                request.setValue("local", forHTTPHeaderField: "X-Studio")
                request.setValue("http://127.0.0.1:17866", forHTTPHeaderField: "Origin")
                let (_, response) = try await http.data(for: request)
                switch (response as? HTTPURLResponse)?.statusCode {
                case 200:
                    // The termination handler, not the HTTP response, ends the application.
                    try await Task.sleep(nanoseconds: 12_000_000_000)
                    if process.isRunning { throw Problem.unconfirmed }
                    return
                case 409: throw Problem.busy
                default: throw Problem.unconfirmed
                }
            }
            try await Task.sleep(nanoseconds: 250_000_000)
        }
        throw Problem.unconfirmed
    }
}

@main
private struct Main {
    @MainActor static func main() {
        let app = NSApplication.shared
        let delegate = Launcher()
        app.delegate = delegate
        app.setActivationPolicy(.accessory)
        withExtendedLifetime(delegate) { app.run() }
    }
}
