"""On-disk layout of a project:

workspace/<slug>/
  project.json          plan + artifact index (see models.Project)
  characters/<id>.png   character reference sheets
  shots/<shot>.png      keyframe per shot
  audio/<shot>.wav      narration per shot
  clips/<shot>.mp4      animated shot with its audio
  output/final.mp4      the finished video (+ .srt, metadata.json)

Artifact paths are stored relative to the project folder so a project can be moved or zipped.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from katha.config import get_settings
from katha.models import Project


def slugify(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_text).strip("-").lower()
    return slug or "project"


class ProjectStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or get_settings().workspace).resolve()

    def dir(self, slug: str) -> Path:
        return self.root / slug

    def path(self, project: Project, relative: str) -> Path:
        """Absolute path of an artifact stored relative to the project folder."""
        return self.dir(project.slug) / relative

    def ensure_dirs(self, slug: str) -> Path:
        base = self.dir(slug)
        for sub in ("characters", "shots", "audio", "clips", "output", "reference"):
            (base / sub).mkdir(parents=True, exist_ok=True)
        return base

    def create(self, project: Project) -> Project:
        if (self.dir(project.slug) / "project.json").exists():
            raise FileExistsError(f"Project '{project.slug}' already exists in {self.root}")
        self.ensure_dirs(project.slug)
        self.save(project)
        return project

    def load(self, slug: str) -> Project:
        file = self.dir(slug) / "project.json"
        if not file.exists():
            raise FileNotFoundError(f"No project '{slug}' in {self.root}")
        return Project.model_validate_json(file.read_text(encoding="utf-8"))

    def save(self, project: Project) -> None:
        file = self.dir(project.slug) / "project.json"
        tmp = file.with_suffix(".json.tmp")
        tmp.write_text(project.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(file)  # atomic, so a crash never leaves a half-written plan

    def has(self, project: Project, relative: str | None) -> bool:
        return bool(relative) and self.path(project, relative).exists()

    def rename(self, project: Project, new_slug: str) -> None:
        """Move a project to workspace/<new_slug>/. Artifact paths are relative, so nothing else
        changes."""
        target = self.dir(new_slug)
        if target.exists():
            raise FileExistsError(f"'{new_slug}' already exists in {self.root}")
        self.dir(project.slug).rename(target)
        project.slug = new_slug
        self.save(project)

    def list(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.parent.name for p in self.root.glob("*/project.json"))
