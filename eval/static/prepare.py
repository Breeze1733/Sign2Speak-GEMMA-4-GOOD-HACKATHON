"""Prepare an isolated performance build from the static Android baseline."""
import argparse
from io import BytesIO
from pathlib import Path
import subprocess
from zipfile import ZipFile

BASE = "aa350691d99cc3cbd7a936e552a508c2226d8cd2"
REPO = Path(__file__).resolve().parents[2]
FILES = [
    "app/src", "app/build.gradle.kts", "app/proguard-rules.pro", "gradle",
    "gradle.properties", "settings.gradle.kts", "build.gradle.kts", "gradlew.bat",
    "gradlew",
]
SUBMIT = '''    fun submitStaticFive() {
        if (!BuildConfig.TIMING_ENABLED || _state.value.isTranslating) return
        val now = PerfTrace.now()
        val trial = PerfTrace.current
        pipelineScope.launch {
            val words = listOf("hungry", "water", "sleep", "food", "thankyou")
            perfWordOrdinal = words.size
            startTranslation(words, "fixed_five", now, trial)
        }
    }

'''


def insert(path, marker, replacement):
    src = path.read_text(encoding="utf8")
    if src.count(marker) != 1:
        raise ValueError(f"Unexpected source layout in {path}")
    path.write_text(src.replace(marker, replacement), encoding="utf8", newline="\n")


def prepare(cpu):
    out = REPO / "eval/runs" / ("static-cpu" if cpu else "static-default")
    if out.exists():
        raise FileExistsError(f"Keep or rename the existing build before regenerating: {out}")
    payload = subprocess.check_output(
        ["git", "archive", "--format=zip", BASE, *("On_device/" + f for f in FILES)],
        cwd=REPO,
    )
    with ZipFile(BytesIO(payload)) as archive:
        out.mkdir(parents=True)
        archive.extractall(out)
    project = out / "On_device"
    pkg = project / "app/src/main/java/com/sign2speak/app"
    marker = "    fun manualTranslate() {"
    insert(pkg / "MainViewModel.kt", marker, SUBMIT + marker)
    hint = '        Text("每词识别后移出双手，再进入打下一个词。", color = Color.White)'
    insert(pkg / "ui/PerfTestPanel.kt", hint,
           '        Button(onClick = { viewModel.submitStaticFive() }) { Text("FIXED M5") }\n' + hint)
    if cpu:
        insert(pkg / "Gloss2TextEngine.kt",
               "engine = tryCreateEngine(gpu = true) ?: tryCreateEngine(gpu = false)",
               "engine = tryCreateEngine(gpu = false)")
    print(project)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Force CPU for the local Gemma engine")
    prepare(parser.parse_args().cpu)
