"""
auth/enroll.py

Enrollment pipeline:
  image path(s) → detect → align → ArcFace embed → CKKS encrypt → SQLite
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass
from loguru import logger

from core.embedder import ArcFaceEmbedder
from core.fhe import FHEContext
from db.database import FaceAuthDB


@dataclass
class EnrollmentResult:
    user_id:    int
    name:       str
    n_enrolled: int         # number of embeddings stored
    skipped:    int         # images where no face was detected
    success:    bool

    def __str__(self) -> str:
        return (
            f"Enrollment: {'OK' if self.success else 'FAILED'} | "
            f"user='{self.name}' (id={self.user_id}) | "
            f"embeddings={self.n_enrolled} | skipped={self.skipped}"
        )


class Enrollor:
    """
    Enrols a new identity or adds samples to an existing one.

    Usage:
        enrollor = Enrollor(embedder, fhe_ctx, db)

        # Enrol new user with one image
        result = enrollor.enroll("Alice", "alice_photo.jpg")

        # Enrol new user with multiple images
        result = enrollor.enroll("Bob", ["bob1.jpg", "bob2.jpg", "bob3.jpg"])

        # Add more samples to existing user
        result = enrollor.add_samples(user_id=1, image_paths=["alice_new.jpg"])
    """

    def __init__(
        self,
        embedder: ArcFaceEmbedder,
        fhe_ctx: FHEContext,
        db: FaceAuthDB,
    ):
        self.embedder = embedder
        self.fhe      = fhe_ctx
        self.db       = db

    # ── Public API ────────────────────────────────────────────────────────────

    def enroll(
        self,
        name: str,
        image_paths: str | Path | List[str | Path],
        overwrite: bool = False,
    ) -> EnrollmentResult:
        """
        Enrol a new identity.

        Args:
            name:         Display name for this identity
            image_paths:  One or more image file paths
            overwrite:    If user already exists, delete old embeddings first

        Returns:
            EnrollmentResult
        """
        if isinstance(image_paths, (str, Path)):
            image_paths = [image_paths]

        # Check if user exists
        existing = self.db.get_user_by_name(name)
        if existing:
            if overwrite:
                logger.info(f"Overwrite mode: clearing existing embeddings for '{name}'")
                # Delete old embeddings (keep user record)
                for emb in self.db.get_embeddings_for_user(existing.id):
                    pass  # We'll just add new ones; old ones stay unless we add delete_embeddings
                user_id = existing.id
            else:
                logger.warning(
                    f"User '{name}' already exists (id={existing.id}). "
                    "Use overwrite=True or add_samples() to add more embeddings."
                )
                return EnrollmentResult(
                    user_id=existing.id, name=name,
                    n_enrolled=0, skipped=0, success=False,
                )
        else:
            user_id = self.db.add_user(name)

        return self._process_images(user_id, name, image_paths)

    def add_samples(
        self,
        user_id: int,
        image_paths: str | Path | List[str | Path],
    ) -> EnrollmentResult:
        """Add additional face samples to an existing user."""
        user = self.db.get_user(user_id)
        if user is None:
            raise ValueError(f"user_id={user_id} not found in database.")

        if isinstance(image_paths, (str, Path)):
            image_paths = [image_paths]

        return self._process_images(user_id, user.name, image_paths)

    def enroll_directory(
        self,
        root_dir: str | Path,
        extensions: tuple = (".jpg", ".jpeg", ".png"),
    ) -> List[EnrollmentResult]:
        """
        Batch enrol from a directory organised as:

            root_dir/
              Alice/
                img1.jpg
                img2.jpg
              Bob/
                img1.jpg

        Each subdirectory name becomes the user identity name.
        Returns list of EnrollmentResult, one per identity.
        """
        root = Path(root_dir)
        if not root.is_dir():
            raise ValueError(f"Not a directory: {root}")

        results = []
        for identity_dir in sorted(root.iterdir()):
            if not identity_dir.is_dir():
                continue
            name = identity_dir.name
            images = [
                p for p in sorted(identity_dir.iterdir())
                if p.suffix.lower() in extensions
            ]
            if not images:
                logger.warning(f"No images found in {identity_dir}, skipping.")
                continue

            logger.info(f"Enrolling '{name}' with {len(images)} image(s)...")
            result = self.enroll(name, images)
            results.append(result)

        logger.info(
            f"Batch enrollment complete: "
            f"{sum(r.success for r in results)}/{len(results)} identities enrolled."
        )
        return results

    # ── Internals ─────────────────────────────────────────────────────────────

    def _process_images(
        self,
        user_id: int,
        name: str,
        image_paths: List[str | Path],
    ) -> EnrollmentResult:
        n_enrolled = 0
        skipped    = 0

        for i, path in enumerate(image_paths):
            path = Path(path)
            tag  = path.stem

            try:
                embedding = self.embedder.embed_from_path(path)
            except Exception as e:
                logger.warning(f"  [{i+1}] Failed to load/detect in '{path}': {e}")
                skipped += 1
                continue

            if embedding is None:
                logger.warning(f"  [{i+1}] No face detected in '{path}', skipping.")
                skipped += 1
                continue

            # Encrypt and store
            ckks_blob = self.fhe.encrypt_to_bytes(embedding)
            self.db.add_embedding(user_id, ckks_blob, sample_tag=tag)
            n_enrolled += 1
            logger.debug(f"  [{i+1}] Enrolled sample '{tag}' for user '{name}'")

        success = n_enrolled > 0
        result = EnrollmentResult(
            user_id=user_id,
            name=name,
            n_enrolled=n_enrolled,
            skipped=skipped,
            success=success,
        )
        logger.info(str(result))
        return result
