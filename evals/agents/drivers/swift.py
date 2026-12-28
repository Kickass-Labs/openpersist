"""Builds and runs the part of a Mac app that asks its model, on any computer with Swift.

The windows of these apps need a Mac, their requests do not: this takes the files that make them, as `openpersist
connect` left them, puts the little that only a Mac has beside them (mac/mac.swift), and a driver of ours on top.
Needs `swiftc` on the PATH, and a libcurl that speaks WebSockets, whose folder CURL can name.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
# Where the files are, which ones, and what has to be different in them away from a Mac. A name with two texts: only what is between them.
PARTS = {
    "wingsuit": ("Sources", ["LLM"], ()),
    "airglide": (
        "Sources/Airglide",
        [
            *(
                "Action",
                "ChatCompletionFields",
                "Client",
                "ModelReply",
            ),
            ("Shortcuts", "struct KeyShortcut", "\n}\n"),
            ("ProviderLimits", "import Foundation", "\n@MainActor"),
            ("ProviderCatalog", "import Foundation", "\n/// Coordinates async"),
            ("IntentPlanner", "struct PlannerCapabilities", "\n}\n"),
            ("ReviewPolicy", "enum ConsentRequirement", "\nstruct ReviewContext"),
            ("MacTools", "struct MacCommand", "\n    static func direct"),
            ("Preferences", "final class KeyMemory", "\n}\n"),
        ],
        (),
    ),
    "open-voice-cursor": ("Sources/Providers", ["Models/*", "Transport/*", "Check/ModelCheck*"], ()),
    "benson": (
        "Sources/Jarvis",
        [
            *("Brain/CustomOpenAIClient", "Brain/LLMRequestTrace", "Brain/LLMResilience", "Brain/LLMTypes"),
            *("Brain/ModelPromptProfile", "Brain/OpenRouterCatalog", "Brain/OpenRouterRouting"),
            *("Brain/ProviderCachePolicy", "App/StageTimingRecorder"),
            "Brain/OfferedActions",
        ],
        (),
    ),
    "glide": (
        "Sources/GlideCore",
        ["*"],
        (
            (r"URLError\.Code\(rawValue: rawCode\)", r"\g<0>!"),
            (r"\n    public static func flags(.|\n)*?\n    }(?=\n)", ""),
        ),
    ),
    "openskydive-nafis": (
        "Sources/OpenSkydive",
        ["Planning", "Domain", ("ControlRoles", "enum ControlRole", "\n    static func labels")],
        ((r"import FoundationModels\n|@Generable\n|    @Guide\((.|\n)*?\)\n(?=    var )", ""),),
    ),
    "mindsurf": (
        "Sources/Jarvis",
        [
            *("Brain/CustomOpenAIClient", "Brain/LLMResilience", "Brain/LLMTypes", "Brain/Gemini"),
            "Brain/StreamingLinePlanParser",
            *("Brain/OpenRouterCatalog", "App/StageTimingRecorder"),
        ],
        (),
    ),
    "osmodive": ("Sources/DiveCore", ["*"], ()),
    "openskydive-ullrai": ("Sources/OpenSkydive", ["OpenRouter", "Intent"], ()),
    "cloudglide": (
        "Sources",
        [
            *("CloudglideCore/Models", "CloudglideCore/Capabilities"),
            ("CloudglideProviders/DecisionPrompt", "public enum DecisionPrompt", "\n}\n"),
            ("CloudglideProviders/DecisionPrompt", "public enum ProviderError", "\n}\n"),
            ("CloudglideCore/TurnEngine", "public enum Streaming", "public protocol ScreenCapture"),
            "CloudglideProviders/DirectAPIProviders",
            ("CloudglideProviders/OpenAICompatibleProvider", "public final class", "\n}\n"),
        ],
        ((r"import CloudglideCore\n", ""),),
    ),
    "altitude": (
        "Sources/AltitudeCore",
        [
            "Providers",
            ("Config", "public enum ProviderKind", "\n}\n"),
            ("Config", "public struct ProviderConfig", "\n}\n"),
        ],
        (),
    ),
    "openskydive-nexting": (
        "Sources/AssistantCore",
        [
            "RealtimeSocket",
            "RealtimeWire",
            ("Planning", "public struct AssistantError", "\n}\n\npublic struct Frame"),
            ("RealtimeConversation", "@MainActor public protocol RealtimeTransport", "\n}\n"),
        ],
        # Linux has no name for how a server proves who it is.
        ((r"NSURLAuthenticationMethodServerTrust", '"server"'),),
    ),
    "tiptour": (
        "TipTour/Voice",
        [
            *("LiveVoiceClient", "OpenAIRealtime"),
            ("VoiceProvider", "struct VoiceFailure", "\n}\n"),
            ("VoiceProvider", "nonisolated enum VoiceProvider", "\n    func speechInput"),
            ("VoiceProvider", "enum LiveVoiceEvent", "\n}\n"),
        ],
        ((r"import Combine\n", ""),),
    ),
    "blueski": (
        "app/Sources",
        [
            "GeminiLive",
            "Providers",
            ("RealtimeWebRTC", "enum RealtimeWebRTCProtocol", "\n/// Offscreen"),
            ("KeychainStore", "enum SecretRedactor", "\n/// Optional macOS"),
            ("CodexAppServer", "struct ToolOutcome", "\n    private let lock"),
            (
                "CodexAppServer",
                "private static func desktopToolSchema",
                "\n    private static let baseInstructions",
            ),
            ("Keys", "struct Shortcut", "\n/// Window-relative"),
            ("Keys", "struct ActionExecutionReceipt", "\nenum Tier1"),
            ("Planner", "struct Decision", "\n/// Async"),
            ("Planner", "enum AgentError", "\nenum Planner"),
            ("Voice", "enum VoiceTurn", "\n    static let moveGestures"),
        ],
        (
            (
                r"(?=struct ToolOutcome|private static func desktopToolSchema)",
                "extension CodexAppServer {\n    ",
            ),
            (r"task\.receive \{", "task.receiveWhole {"),
        ),
    ),
}
SKIP = {
    "Microphone",
    "VoiceInput",
    "ResponsesSocket",
    "Prompt",
    "CrashMarker",
}  # unless a part of it is named


def sources(repo: Path, name: str, to: Path) -> list[Path]:
    folder, parts, differences = PARTS[name]
    texts = {}
    for part in parts:
        file, first, last = (part, "", "") if isinstance(part, str) else part
        for path in sorted((repo / folder).glob(f"{file}.swift")):
            if path.stem in SKIP and not first:
                continue
            text = re.sub(r"config(uration)?\.waitsForConnectivity = false\n", "", path.read_text())
            if first:
                start = text.index(first)
                text = text[start : text.index(last, start)] + "\n}\n" * (last[1] in "} ")
            for pattern, other in differences:
                text = re.sub(pattern, other, text)
            texts[path.name] = texts.get(path.name, "import Foundation\n") + text
    for ours in (repo / folder).rglob(
        "OpenpersistChat.swift"
    ):  # not in those with a live connection of their own
        texts[ours.name] = ours.read_text()
    texts["main.swift"] = (HERE / "mac" / f"{name}.swift").read_text()
    for file, text in texts.items():
        (to / file).write_text(text)
    return [to / file for file in texts]


def main():
    repo, name = Path(sys.argv[1]), sys.argv[2]
    built = Path(os.environ["FILES"]) / "built" / name
    shutil.rmtree(built, ignore_errors=True)
    built.mkdir(parents=True)
    libraries = Path(shutil.which("swiftc")).resolve().parents[1] / "lib/swift/linux"
    env = os.environ | {"LD_LIBRARY_PATH": f"{libraries}"}

    def swiftc(*arguments):
        done = subprocess.run(
            ["swiftc", "-swift-version", "5", "-suppress-warnings", *arguments],
            cwd=built,
            env=env,
            check=False,
        )
        if done.returncode:
            sys.exit(done.returncode)

    module = ("-parse-as-library", "-emit-module", "-I", ".", "-module-name")
    swiftc(*module, "Mac", "-emit-object", "-o", "Mac.o", HERE / "mac" / "mac.swift")
    (built / "same.swift").write_text("@_exported import Mac\n")
    for frameworks in ("os", "OSLog", "CoreGraphics", "Security", "AppKit", "AVFoundation", "CryptoKit"):
        swiftc(*module, frameworks, "same.swift")
    mac = ("-Xfrontend", "-import-module", "-Xfrontend", "Mac")
    swiftc(
        "-I",
        ".",
        *mac,
        "-module-name",
        "Agent",
        "-package-name",
        "agent",
        "-o",
        "agent",
        "Mac.o",
        *sources(repo, name, built),
    )
    curl = os.environ.get("CURL", "")
    env["LD_LIBRARY_PATH"] = f"{curl}:{libraries}"
    sys.exit(subprocess.run([built / "agent"], env=env, check=False).returncode)


if __name__ == "__main__":
    main()
