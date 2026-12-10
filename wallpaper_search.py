import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import torch
from PIL import Image, ImageOps

from search_photos import CHECKPOINT, PhotoSearch


PAGE = Path(__file__).with_name("wallpaper_search.html")


def serve(folder: Path, port: int, checkpoint: Path = CHECKPOINT) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index = PhotoSearch(folder, device, checkpoint)
    photo_ids = {path: number for number, path in enumerate(index.paths)}
    folder_version = 0
    index_progress = None
    index_lock = Lock()
    progress_lock = Lock()
    reindex_lock = Lock()
    page = PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send_content(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status: int, body: dict) -> None:
            self.send_content(status, "application/json", json.dumps(body).encode("utf-8"))

        def check_host(self) -> bool:
            if self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                return True
            self.send_json(403, {"error": "Open the search page from its local address."})
            return False

        def folder_info(self) -> dict:
            return {"folder": str(folder), "photo_count": len(index.paths)}

        def do_GET(self) -> None:
            if not self.check_host():
                return
            if self.path == "/":
                self.send_content(200, "text/html; charset=utf-8", page)
                return
            if self.path == "/folder":
                with index_lock:
                    info = self.folder_info()
                self.send_json(200, info)
                return
            if self.path == "/index-progress":
                with progress_lock:
                    progress = index_progress
                self.send_json(200, {"progress": progress})
                return

            segments = self.path.removeprefix("/photo/").split("/")
            if not self.path.startswith("/photo/") or len(segments) != 2:
                self.send_error(404)
                return
            version, photo_id = segments
            if not (len(photo_id) <= 10 and photo_id.isascii() and photo_id.isdecimal()):
                self.send_error(404)
                return
            number = int(photo_id)
            with index_lock:
                path = index.paths[number] if version == str(folder_version) and number < len(index.paths) else None
            if path is None:
                self.send_error(404)
                return

            try:
                with Image.open(path) as image:
                    thumbnail = ImageOps.exif_transpose(image).convert("RGB")
                    thumbnail.thumbnail((720, 720))
                    output = io.BytesIO()
                    thumbnail.save(output, format="JPEG", quality=86)
            except (OSError, Image.DecompressionBombError):
                self.send_error(404, "Photo is unavailable")
                return
            self.send_content(200, "image/jpeg", output.getvalue())

        def do_POST(self) -> None:
            if not self.check_host():
                return
            if self.path not in {"/search", "/directories", "/choose-folder"}:
                self.send_error(404)
                return
            if self.headers.get_content_type() != "application/json":
                self.send_json(415, {"error": "Send an application/json request."})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError
                body = json.loads(self.rfile.read(length))
            except ValueError:
                self.send_json(400, {"error": "Invalid request."})
                return

            if self.path in {"/directories", "/choose-folder"}:
                path = body.get("folder") if isinstance(body, dict) else None
                if not isinstance(path, str) or not path or "\x00" in path:
                    self.send_json(400, {"error": "Enter a folder path."})
                    return
                try:
                    selected = Path(path).expanduser()
                    if not selected.is_absolute():
                        raise ValueError
                    selected = selected.resolve(strict=True)
                    if not selected.is_dir():
                        raise ValueError
                except (OSError, RuntimeError, ValueError):
                    self.send_json(422, {"error": "Couldn’t open that folder. Check the path and try again."})
                    return

                if self.path == "/directories":
                    self.list_directories(selected)
                else:
                    self.choose_folder(selected)
                return

            query = body.get("caption") if isinstance(body, dict) else None
            if not isinstance(query, str) or not query.strip():
                self.send_json(400, {"error": "Enter a description to search your photos."})
                return

            with index_lock:
                matches = index.search(query.strip())
                info = self.folder_info()
                info["matches"] = [
                    {"name": path.name, "score": score, "url": f"/photo/{folder_version}/{photo_ids[path]}"}
                    for path, score in matches
                ]
            self.send_json(200, info)

        def list_directories(self, selected: Path) -> None:
            try:
                entries = sorted(
                    (entry.name for entry in selected.iterdir()
                     if not entry.name.startswith(".") and entry.is_dir()),
                    key=str.casefold,
                )
            except OSError:
                self.send_json(422, {"error": "This folder can’t be read. Try another location."})
                return
            self.send_json(200, {
                "folder": str(selected),
                "parent": str(selected.parent) if selected.parent != selected else None,
                "directories": entries,
            })

        def choose_folder(self, selected: Path) -> None:
            nonlocal folder, folder_version, index_progress, photo_ids
            if not reindex_lock.acquire(blocking=False):
                self.send_json(409, {"error": "Another folder is being indexed. Try again when it’s ready."})
                return

            try:
                def report_progress(checked: int, total: int, indexed: int) -> None:
                    nonlocal index_progress
                    with progress_lock:
                        index_progress = {
                            "folder": str(selected), "checked": checked, "total": total,
                            "indexed": indexed,
                        }

                with progress_lock:
                    index_progress = {"folder": str(selected), "total": None}
                try:
                    with index_lock:
                        index.set_folder(selected, on_progress=report_progress)
                        folder = selected
                        photo_ids = {path: number for number, path in enumerate(index.paths)}
                        folder_version += 1
                        info = self.folder_info()
                except ValueError as error:
                    self.send_json(422, {"error": str(error)})
                    return
                except OSError:
                    self.send_json(422, {"error": "The selected folder could not be read."})
                    return
                except RuntimeError as error:
                    self.log_error("Photo indexing failed: %s", error)
                    self.send_json(500, {"error": "The model couldn’t finish indexing this folder."})
                    return
                self.send_json(200, info)
            finally:
                with progress_lock:
                    index_progress = None
                reindex_lock.release()

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Indexed {len(index.paths)} photos on {device} with {checkpoint.name}. Open http://127.0.0.1:{port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search photos by caption in a local web page.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT, help="ResNet-18 and DistilBERT checkpoint")
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error("Provide an existing wallpaper folder.")
    if not 1 <= args.port <= 65535:
        parser.error("Provide a port between 1 and 65535.")
    serve(args.folder.resolve(), args.port, args.checkpoint)
