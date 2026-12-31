// Run with `swift finder-tags.swift [photo-folder]` before Save to Folder.
import AppKit

func log(_ message: String, error: Bool = false) {
    let stream = error ? FileHandle.standardError : FileHandle.standardOutput
    stream.write(Data("[\(Date().ISO8601Format())] \(message)\n".utf8))
}

struct Problem: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

struct Target: Decodable {
    let path: String
    let selected: Bool
    let fileSize: Int64
    let lastModified: Int64

    func openJPEG(in root: Int32) throws -> Int32 {
        let ext = (path as NSString).pathExtension.lowercased()
        guard ["jpg", "jpeg"].contains(ext), !path.hasPrefix("/"), !path.contains("\0"),
              !path.split(separator: "/").contains(where: { $0.hasPrefix(".") }) else {
            throw Problem("Invalid JPEG path.")
        }
        let fd = openat(root, path, O_RDONLY | O_NOFOLLOW_ANY | O_NONBLOCK)
        guard fd >= 0 else { throw Problem("Cannot open JPEG: \(String(cString: strerror(errno))).") }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_nlink == 1,
              info.st_size == fileSize,
              abs(Double(info.st_mtimespec.tv_sec) * 1000 + Double(info.st_mtimespec.tv_nsec) / 1e6
                  - Double(lastModified)) < 2 else {
            close(fd)
            throw Problem("File changed or is not a regular photo.")
        }
        return fd
    }
}

// URL.tagNames alone drops custom tag colors that aren't registered on this Mac.
let tagKey = "com.apple.metadata:_kMDItemUserTags"
let infoKey = "com.apple.FinderInfo"
func attribute(_ fd: Int32, _ attribute: String) throws -> Data? {
    let size = fgetxattr(fd, attribute, nil, 0, 0, 0)
    if size < 0 && errno == ENOATTR { return nil }
    if size < 0 { throw Problem("Cannot read \(attribute): \(String(cString: strerror(errno))).") }
    guard size > 0 else { throw Problem("Empty \(attribute).") }
    var data = Data(count: size)
    guard data.withUnsafeMutableBytes({ fgetxattr(fd, attribute, $0.baseAddress, size, 0, 0) }) == size else {
        throw Problem("Finder tags changed while reading.")
    }
    return data
}

func store(_ fd: Int32, _ key: String, _ data: Data) throws {
    guard data.withUnsafeBytes({ fsetxattr(fd, key, $0.baseAddress, data.count, 0, 0) }) == 0 else {
        throw Problem("Cannot write \(key): \(String(cString: strerror(errno))).")
    }
    guard try attribute(fd, key) == data else { throw Problem("Could not verify \(key) after writing.") }
}

struct FinderTags {
    let tags: [String]
    let info: Data
    // Finder also keeps a single label color in bits 1–3 of the Finder flags.
    var label: UInt8 { info[9] & 0x0e }

    init(_ fd: Int32) throws {
        tags = try attribute(fd, tagKey).map { try PropertyListDecoder().decode([String].self, from: $0) } ?? []
        info = try attribute(fd, infoKey) ?? Data(count: 32)
        guard info.count == 32 else { throw Problem("Invalid Finder info.") }
    }

    func restore(_ fd: Int32, selected: Bool) throws -> String {
        let current = try FinderTags(fd)
        var merged = current.tags
        func name(_ tag: String) -> String { String(tag.prefix { $0 != "\n" }) }
        for tag in tags where !merged.contains(where: { name($0) == name(tag) }) {
            merged.append(tag)
        }
        let restored = merged.count - current.tags.count
        let addRed = selected && !merged.contains(where: { name($0) == "Red" })
        if addRed { merged.append("Red\n6") }
        if merged != current.tags {
            try store(fd, tagKey, PropertyListEncoder().encode(merged))
        }
        if current.label == 0 && (label != 0 || selected) {
            var info = current.info
            info[9] |= label != 0 ? label : 6 << 1
            try store(fd, infoKey, info)
        }
        let result = selected ? (addRed ? "added Red" : "already Red") : "not selected"
        return restored > 0 ? "\(result); restored \(restored) existing tag(s)" : result
    }
}

struct Request: Decodable {
    let `protocol`: String
    let state: String
    let id: String
    let files: [Target]?
}

struct Reply: Encodable {
    let `protocol` = "hockey-pic-finder-v1"
    var state = "idle"
    var id = ""
    var tagged = 0
    var error: String?
    var skipped: [String] = []
}

func chooseFolder() throws -> URL {
    if CommandLine.arguments.count == 2 {
        return URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
    }
    guard CommandLine.arguments.count == 1 else { throw Problem("Usage: swift finder-tags.swift [photo-folder]") }
    NSApplication.shared.setActivationPolicy(.accessory)
    NSApp.activate(ignoringOtherApps: true)
    let panel = NSOpenPanel()
    panel.message = "Choose the same folder you opened in Hockey Pic Studio."
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    guard panel.runModal() == .OK, let folder = panel.url else { exit(0) }
    return folder
}

var stopping = false
func run() throws {
    let folder = try chooseFolder().resolvingSymlinksInPath()
    let root = open(folder.path, O_RDONLY | O_DIRECTORY)
    guard root >= 0 else { throw Problem("Cannot open the photo folder.") }
    defer { close(root) }
    let mailbox = folder.appendingPathComponent(".hockey-pic-finder.json")
    let encoder = JSONEncoder()
    try encoder.encode(Reply()).write(to: mailbox, options: .withoutOverwriting)
    signal(SIGINT) { _ in stopping = true }
    signal(SIGTERM) { _ in stopping = true }
    signal(SIGHUP) { _ in stopping = true }
    log("Ready for Save to Folder in \(folder.path.debugDescription). Press Control-C after saving to stop.")
    log("Watching \(mailbox.lastPathComponent). Choose this same folder in Hockey Pic.")
    var pending: String?
    var snapshots: [String: FinderTags] = [:]
    while !stopping {
        Thread.sleep(forTimeInterval: 0.15)
        let request = try JSONDecoder().decode(Request.self, from: Data(contentsOf: mailbox))
        guard request.protocol == Reply().protocol else { throw Problem("Unexpected helper file.") }
        guard let files = request.files else { continue }
        let batch = "Save \(request.id.prefix(8))"
        let started = Date()
        var reply = Reply(id: request.id)
        do {
            switch request.state {
            case "prepare" where pending == nil:
                log("\(batch): reading existing Finder tags for \(files.count) JPEGs.")
                for file in files {
                    do {
                        let fd = try file.openJPEG(in: root)
                        defer { close(fd) }
                        snapshots[file.path] = try FinderTags(fd)
                    } catch {
                        log("\(batch): skipping \(file.path.debugDescription): \(error.localizedDescription)", error: true)
                        reply.skipped.append(file.path)
                    }
                }
                pending = request.id
                reply.state = "prepared"
                log("\(batch): prepared \(snapshots.count), skipped \(reply.skipped.count). Waiting for the browser to finish saving.")
            case "apply" where request.id == pending:
                log("\(batch): browser confirmed \(files.count) of \(snapshots.count) prepared JPEGs.")
                var failures = 0
                for (index, file) in files.enumerated() {
                    let progress = "\(batch) [\(index + 1)/\(files.count)] \(file.path.debugDescription)"
                    do {
                        guard let original = snapshots[file.path] else { throw Problem("No tag snapshot.") }
                        let fd = try file.openJPEG(in: root)
                        defer { close(fd) }
                        let result = try original.restore(fd, selected: file.selected)
                        log("\(progress): \(result).")
                        if file.selected { reply.tagged += 1 }
                    } catch {
                        failures += 1
                        log("\(progress): \(error.localizedDescription)", error: true)
                        reply.error = "Some Finder tags could not be saved. Check Terminal."
                    }
                }
                log("\(batch): Red in Finder: \(reply.tagged) selected JPEGs. Tagging failures: \(failures).")
            default:
                throw Problem("Unexpected save request. Use only one Hockey Pic tab at a time.")
            }
        } catch {
            log("\(batch): \(error.localizedDescription)", error: true)
            reply.error = error.localizedDescription
        }
        if reply.state == "idle" {
            pending = nil
            snapshots.removeAll()
        }
        try encoder.encode(reply).write(to: mailbox, options: .atomic)
        log("\(batch): replied \(reply.state) in \(Int(Date().timeIntervalSince(started) * 1000)) ms.")
    }
    guard unlinkat(root, mailbox.lastPathComponent, 0) == 0 else { throw Problem("Cannot remove helper file.") }
    log("Stopped. Removed \(mailbox.lastPathComponent).")
}

do {
    try run()
} catch {
    log("Finder helper: \(error.localizedDescription)", error: true)
    exit(1)
}
