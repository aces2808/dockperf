"""Minimal helper for timing user-service podman builds, including parallel runs.

Run from repo root (or any directory) with:

    python perf/podmanperf.py

By default the script triggers 100 parallel builds with unique tags, logging
duration for each and cleaning the podman environment before and after.
"""

from __future__ import annotations

import logging
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Union


USER_SERVICE_PATH = Path("/opt/appl/puzzles/user-service")
DEFAULT_IMAGE_TAG = "user-service:perf"
logger = logging.getLogger(__name__)


def _remove_podman_resources(
    *,
    resource_name: str,
    list_cmd: list[str],
    remove_cmd: list[str],
) -> None:
    """Utility to remove podman resources (containers, images, volumes)."""

    logger.info("Checking for existing podman %s", resource_name)
    try:
        list_result = subprocess.run(
            list_cmd,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as err:
        logger.error("Unable to list podman %s: %s", resource_name, err.stderr.strip())
        raise

    resource_ids = [rid for rid in list_result.stdout.splitlines() if rid.strip()]
    if not resource_ids:
        logger.info("No podman %s to remove", resource_name)
        return

    try:
        subprocess.run(
            remove_cmd + resource_ids,
            check=True,
            capture_output=True,
            text=True,
        )
        logger.info("Removed %d podman %s", len(resource_ids), resource_name)
    except subprocess.CalledProcessError as err:
        logger.error(
            "Failed to remove podman %s (%s): %s",
            resource_name,
            len(resource_ids),
            err.stderr.strip(),
        )
        raise


def _remove_podman_images(preserve_images: List[str] | None = None) -> None:
    """Remove podman images except those explicitly preserved."""

    preserve_set = {img.lower() for img in preserve_images or []}
    logger.info(
        "Removing podman images (preserving: %s)",
        ", ".join(sorted(preserve_set)) if preserve_set else "none",
    )

    try:
        list_result = subprocess.run(
            ["podman", "images", "--format", "{{.Repository}}:{{.Tag}} {{.ID}}"],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as err:
        logger.error("Unable to list podman images: %s", err.stderr.strip())
        raise

    removable_ids: List[str] = []
    for line in list_result.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        name, image_id = parts
        if name.lower() in preserve_set:
            logger.debug("Preserving image %s", name)
            continue
        removable_ids.append(image_id)

    if not removable_ids:
        logger.info("No podman images to remove")
        return

    try:
        subprocess.run(
            ["podman", "rmi", "-f", *removable_ids],
            check=True,
            capture_output=True,
            text=True,
        )
        logger.info("Removed %d podman images", len(removable_ids))
    except subprocess.CalledProcessError as err:
        logger.error(
            "Failed to remove podman images (%s): %s",
            len(removable_ids),
            err.stderr.strip(),
        )
        raise


def _collect_base_images(project_root: Path) -> List[str]:
    """Collect base image references from the Dockerfile to preserve them."""

    dockerfile_path = project_root / "Dockerfile"
    if not dockerfile_path.exists():
        return []

    base_images: List[str] = []
    for raw_line in dockerfile_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper().startswith("FROM"):
            parts = line.split()
            if len(parts) >= 2:
                base_images.append(parts[1])
    return base_images


def reset_podman_state(
    preserve_images: List[str] | None = None,
    *,
    remove_images: bool = True,
) -> None:
    """Remove containers, volumes, and optionally images for a clean build."""

    _remove_podman_resources(
        resource_name="containers",
        list_cmd=["podman", "ps", "-aq"],
        remove_cmd=["podman", "rm", "-f"],
    )
    _remove_podman_resources(
        resource_name="volumes",
        list_cmd=["podman", "volume", "ls", "-q"],
        remove_cmd=["podman", "volume", "rm", "-f"],
    )
    if remove_images:
        _remove_podman_images(preserve_images)
    else:
        logger.info("Skipping podman image cleanup to preserve build cache")


def build_user_service_container(
    project_root: Union[str, Path] = USER_SERVICE_PATH,
    image_tag: str = DEFAULT_IMAGE_TAG,
    cleanup: bool = True,
) -> Dict[str, Union[str, float]]:
    """Build the user-service podman image with optional environment cleanup.

    Args:
            project_root: Path to the user-service project containing the podmanfile.
            image_tag: Temporary podman image tag applied during the build.
            cleanup: Whether to reset the entire podman environment before/after.

    Returns:
            Dict containing the tag, elapsed seconds, and captured stdout/stderr.
    """

    project_root = Path(project_root).resolve()
    if not project_root.exists():
        logger.error("Provided project path does not exist: %s", project_root)
        raise FileNotFoundError(f"Project path does not exist: {project_root}")

    base_images = _collect_base_images(project_root)
    if cleanup:
        reset_podman_state(base_images, remove_images=False)

    build_cmd = ["podman", "build", "-t", image_tag, str(project_root)]
    cleanup_cmd = ["podman", "rmi", "-f", image_tag]

    logger.info("Starting podman build: %s", " ".join(build_cmd))

    start = time.perf_counter()
    try:
        build_result = subprocess.run(
            build_cmd,
            check=True,
            capture_output=True,
            text=True,
        )

        duration = time.perf_counter() - start
        logger.info("podman build finished in %.2f seconds", duration)

        cleanup_result = subprocess.run(cleanup_cmd, capture_output=True, text=True)
        if cleanup_result.returncode == 0:
            logger.info("Removed temporary image %s", image_tag)
        else:
            logger.warning("Failed to remove image %s: %s", image_tag, cleanup_result.stderr.strip())

        return {
            "image_tag": image_tag,
            "duration_seconds": duration,
            "stdout": build_result.stdout.strip(),
            "stderr": build_result.stderr.strip(),
        }
    except subprocess.CalledProcessError as err:
        duration = time.perf_counter() - start
        logger.error(
            "podman build failed after %.2f seconds with exit code %s: %s",
            duration,
            err.returncode,
            err.stderr.strip(),
        )
        raise
    finally:
        if cleanup:
            try:
                reset_podman_state(base_images, remove_images=False)
                logger.info("Post-build podman cleanup complete")
            except subprocess.CalledProcessError as err:
                logger.warning("Post-build cleanup encountered an error: %s", err)


def run_parallel_builds(
    total_runs: int = 100,
    project_root: Union[str, Path] = USER_SERVICE_PATH,
    max_workers: int | None = None,
) -> Dict[str, Any]:
    """Execute multiple podman builds in parallel using unique tags."""

    if total_runs <= 0:
        raise ValueError("total_runs must be positive")

    project_root = Path(project_root)
    base_images = _collect_base_images(project_root)
    tags = [f"{DEFAULT_IMAGE_TAG}-{idx}" for idx in range(total_runs)]
    workers = max_workers or min(total_runs, 16)
    summary: Dict[str, Any] = {
        "successes": [],
        "failures": {},
    }

    reset_podman_state(base_images, remove_images=False)
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    build_user_service_container,
                    project_root,
                    tag,
                    False,
                ): tag
                for tag in tags
            }
            for future in as_completed(futures):
                tag = futures[future]
                try:
                    summary["successes"].append(future.result())
                except Exception as err:
                    logger.error("Parallel build failed for %s: %s", tag, err)
                    summary["failures"][tag] = str(err)
    finally:
        reset_podman_state(base_images, remove_images=False)

    return summary


def main() -> None:
    """Entry point for manual runs."""

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    total_runs = 100
    logger.info("Launching %s parallel podman builds", total_runs)
    try:
        summary = run_parallel_builds(total_runs)
    except FileNotFoundError as err:
        logger.error("Configuration error: %s", err)
        return
    except subprocess.CalledProcessError as err:
        logger.error("Podman command failed during setup: %s", err)
        return

    successes: List[Dict[str, Union[str, float]]] = summary["successes"]
    failures: Dict[str, str] = summary["failures"]

    if successes:
        avg_duration = sum(item["duration_seconds"] for item in successes) / len(successes)
    else:
        avg_duration = 0.0

    print(
        "Completed {success} builds, {fail} failures. Avg duration: {avg:.2f}s".format(success=len(successes), fail=len(failures), avg=avg_duration)
    )
    if failures:
        logger.error("Failed tags: %s", ", ".join(sorted(failures.keys())))
    else:
        logger.info("All parallel builds completed successfully")


if __name__ == "__main__":
    main()
