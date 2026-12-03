"""Tag wheels containing an executable as platform-specific, without a Python ABI."""

import json
import platform
import runpy
import shutil
import tomllib
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist
from setuptools.dist import Distribution

SHARED_DATA = (
    "default_config.toml",
    "models.yaml",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/chat_template.jinja",
    "tokenizer/README.md",
)


class BuildPy(build_py):
    def run(self):
        if not self.editable_mode:
            # Removed modules and native assets must not survive a previous build.
            package = Path(self.build_lib) / "muse_glimmer"
            if package.exists():
                shutil.rmtree(package)
        super().run()
        if not self.editable_mode:
            for name in SHARED_DATA:
                destination = Path(self.build_lib) / "muse_glimmer" / name
                self.mkpath(str(destination.parent))
                self.copy_file(str(Path(__file__).parent / name), str(destination))

    def get_outputs(self, include_bytecode=1):
        outputs = super().get_outputs(include_bytecode)
        for name in SHARED_DATA:
            path = str(Path(self.build_lib) / "muse_glimmer" / name)
            if path not in outputs:
                outputs.append(path)
        return outputs

    def get_output_mapping(self):
        return {
            **super().get_output_mapping(),
            **{
                str(Path(self.build_lib) / "muse_glimmer" / name): str(Path(__file__).parent / name)
                for name in SHARED_DATA
            },
        }


class SourceDist(sdist):
    user_options = [*sdist.user_options, ("cuda-stb-dir=", None, "include prepared STB headers for an offline CUDA build")]

    def initialize_options(self):
        super().initialize_options()
        self.cuda_stb_dir = None

    def run(self):
        self.acquisition = runpy.run_path(str(Path(__file__).parent / "packaging/source.py"))
        self.source = self.acquisition["source_checkout"](all_backends=self.cuda_stb_dir is None)
        super().run()

    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        destination = Path(base_dir) / "third-party/executorch"
        self.acquisition["copy_sources"](self.source, destination)
        if self.cuda_stb_dir:
            shutil.copytree(self.cuda_stb_dir, destination.parent / "stb")
        # Keep the source archive below PyPI's size limit without dropping build inputs.
        for path in destination.rglob("*"):
            if path.is_file() and (
                "docs" in path.relative_to(destination).parts
                or path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".mp4", ".svg", ".pdf"}
            ):
                path.unlink()
        (destination.parent / "executorch-source.json").write_text(
            json.dumps(self.acquisition["source_metadata"]()) + "\n"
        )


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        # Linux native payloads must install into platlib for auditwheel.
        return platform.system() == "Linux" or super().has_ext_modules()


class PlatformWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False
        provenance = Path(__file__).parent / "python/src/muse_glimmer/_vendor/provenance.json"
        if platform.system() == "Darwin" and provenance.is_file():
            if json.loads(provenance.read_text()).get("native_patch"):
                self.build_number = "1metaljit"

    def get_tag(self):
        if platform.system() == "Linux" and platform.machine() == "x86_64":
            return "py3", "none", "linux_x86_64"
        # pip uses major-only compatibility tags for macOS 11+.
        major = metadata["tool"]["muse-glimmer"]["macos-deployment-target"].split(".")[0]
        return "py3", "none", f"macosx_{major}_0_arm64"


root = Path(__file__).parent
metadata = tomllib.loads((root / "pyproject.toml").read_text())
version = metadata["project"]["version"]
repository = "https://github.com/mergennachin/muse-glimmer"
source_url = f"{repository}/tree/v{version}"
# Use the same installation instructions on GitHub and PyPI.
readme = (root / "README.md").read_text()
readme = readme.replace(
    "(default_config.toml)", f"({repository}/blob/v{version}/default_config.toml)"
)
readme = readme.replace('src="img/', f'src="{repository}/raw/v{version}/img/')

setup(
    distclass=NativeDistribution,
    cmdclass={"bdist_wheel": PlatformWheel, "build_py": BuildPy, "sdist": SourceDist},
    long_description=readme,
    long_description_content_type="text/markdown",
    project_urls={"Repository": repository, "Source": source_url, "Issues": f"{repository}/issues"},
)
