import json
import re
import time
from pathlib import Path


class AgentMemory:
    MEMORY_TYPES = ("user", "feedback", "project", "reference")
    CONSOLIDATE_THRESHOLD = 20

    def __init__(
        self,
        memory_dir: Path,
        memory_index: Path,
        client,
        model,
    ):
        self.memory_dir = memory_dir
        self.memory_index = memory_index
        self.client = client
        self.model = model

    def extract_text(self, content) -> str:
        """Extract text from LLM response content blocks."""
        if not isinstance(content, list):
            return str(content)
        return "\n".join(
            getattr(block, "text", "")
            for block in content
            if getattr(block, "type", None) == "text"
        )

    # Extract metadata and body content from a memory file.
    def _parse_frontmatter(self, text: str) -> tuple[dict, str]:
        if not text.startswith("---"):
            return {}, text
        parts = text.split("---", 2)
        if len(parts) < 3:
            return {}, text
        meta = {}
        for line in parts[1].strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip().strip('"').strip("'")
        return meta, parts[2].strip()

    def write_memory_file(self, name: str, mem_type: str, description: str, body: str):
        """Write a single memory file with YAML frontmatter."""
        slug = name.lower().replace(" ", "-").replace("/", "-")
        if slug == "memory":
            slug = "memory-note"
        filename = f"{slug}.md"
        filepath = self.memory_dir / filename
        description = " ".join(description.split())
        filepath.write_text(
            f"---\nname: {name}\ndescription: {description}\ntype: {mem_type}\n---\n\n{body}\n"
        )
        self._rebuild_index()
        return filepath

    def _rebuild_index(self):
        """Rebuild MEMORY.md index from all memory files."""
        lines = []
        for f in sorted(self.memory_dir.glob("*.md")):
            if f.name == "MEMORY.md":
                continue
            raw = f.read_text()
            meta, body = self._parse_frontmatter(raw)
            name = meta.get("name", f.stem)
            desc = meta.get("description", body.split("\n")[0][:80])
            lines.append(f"- [{name}]({f.name}) — {desc}")
        self.memory_index.write_text("\n".join(lines) + "\n" if lines else "")

    def read_memory_index(self) -> str:
        """Read MEMORY.md index."""
        if not self.memory_index.exists():
            return ""
        text = self.memory_index.read_text().strip()
        return text

    def read_memory_file(self, filename: str) -> str | None:
        """Read a single memory file's full content."""
        path = self.memory_dir / filename
        if not path.exists():
            return None
        return path.read_text()

    def list_memory_files(self) -> list[dict]:
        """List all memory files with metadata."""
        result = []
        for f in sorted(self.memory_dir.glob("*.md")):
            if f.name == "MEMORY.md":
                continue
            raw = f.read_text()
            meta, body = self._parse_frontmatter(raw)
            result.append(
                {
                    "filename": f.name,
                    "name": meta.get("name", f.stem),
                    "description": meta.get("description", ""),
                    "type": meta.get("type", "user"),
                    "body": body,
                }
            )
        return result

    def _strip_memories(self, text: str) -> str:
        """Remove injected <relevant_memories> blocks from text."""
        pattern = re.compile(
            r"<relevant_memories>.*?</relevant_memories>\s*", re.DOTALL
        )
        stripped_content = pattern.sub("", text)
        return stripped_content

    def select_relevant_memories(self, messages: list, max_items: int = 5) -> list[str]:
        """Select relevant memory filenames by matching recent conversation against
        memory names/descriptions. Uses a simple LLM call (or falls back to keyword
        matching on name+description)."""
        files = self.list_memory_files()
        if not files:
            return []
        # Collect recent user text for context
        recent_texts = []
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if not isinstance(content, str):
                    continue
                content = self._strip_memories(content)
                if content.strip():
                    recent_texts.append(content)
                if len(recent_texts) >= 3:
                    break
        recent = "\n".join(reversed(recent_texts))[:2000]
        if not recent.strip():
            return []
        # Build catalog of name + description for LLM to choose from
        catalog_lines = []
        for i, f in enumerate(files):
            catalog_lines.append(f"{i}: {f['name']} — {f['description']}")
        catalog = "\n".join(catalog_lines)
        prompt = (
            "Given the recent conversation and the memory catalog below, "
            "select the indices of memories that are clearly relevant. "
            "Return ONLY a JSON array of integers, e.g. [0, 3]. "
            "If none are relevant, return [].\n\n"
            f"Recent conversation:\n{recent}\n\n"
            f"Memory catalog:\n{catalog}"
        )
        try:
            response = self.client.messages.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
            )
            text = self.extract_text(response.content).strip()
            # Extract JSON array from response
            match = re.search(r"\[.*?\]", text, re.DOTALL)
            if match:
                indices = json.loads(match.group())
                selected = []
                for idx in indices:
                    if isinstance(idx, int) and 0 <= idx < len(files):
                        filename = files[idx]["filename"]
                        if filename not in selected:
                            selected.append(filename)
                        if len(selected) >= max_items:
                            break
                return selected
        except Exception:
            pass

        # Fallback: keyword matching on name + description
        keywords = [w.lower() for w in recent.split() if len(w) > 3]
        selected = []
        for f in files:
            text = (f["name"] + " " + f["description"]).lower()
            if any(kw in text for kw in keywords):
                selected.append(f["filename"])
                if len(selected) >= max_items:
                    break
        return selected

    def load_memories(self, messages: list) -> str:
        """Load relevant memory content for injection into context."""
        selected_files = self.select_relevant_memories(messages)
        if not selected_files:
            return ""
        parts = ["<relevant_memories>"]
        for filename in selected_files:
            content = self.read_memory_file(filename)
            if content:
                parts.append(content)
        parts.append("</relevant_memories>")
        return "\n\n".join(parts)

    def extract_memories(self, messages: list):
        """Extract new memories from recent dialogue. Runs after each turn."""
        # Collect recent conversation text
        dialogue_parts = []
        for msg in messages[-10:]:
            role = msg.get("role", "?")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    str(getattr(b, "text", ""))
                    for b in content
                    if getattr(b, "type", None) == "text"
                )
            content = self._strip_memories(content)
            if isinstance(content, str) and content.strip():
                dialogue_parts.append(f"{role}: {content}")
        dialogue = "\n".join(dialogue_parts)
        if not dialogue.strip():
            return
        # Check existing memories to avoid duplicates
        existing = self.list_memory_files()
        existing_desc = (
            "\n".join(f"- {m['name']}: {m['description']}" for m in existing)
            if existing
            else "(none)"
        )
        prompt = (
            "Extract user preferences, constraints, or project facts from this dialogue.\n"
            "Return a JSON array. Each item: {name, type, description, body}.\n"
            "- name: short kebab-case identifier (e.g. 'user-preference-tabs')\n"
            "- type: one of 'user' (user preference), 'feedback' (guidance), "
            "'project' (project fact), 'reference' (external pointer)\n"
            "- description: one-line summary for index lookup\n"
            "- body: full detail in markdown\n"
            "If nothing new or already covered by existing memories, return [].\n\n"
            f"Existing memories:\n{existing_desc}\n\n"
            f"Dialogue:\n{dialogue[:4000]}"
        )
        try:
            response = self.client.messages.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=800,
            )
            text = self.extract_text(response.content).strip()
            # Extract JSON array from response
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if not match:
                return
            items = json.loads(match.group())
            if not items:
                return
            count = 0
            for mem in items:
                name = mem.get("name", f"memory_{int(time.time())}")
                mem_type = mem.get("type", "user")
                desc = mem.get("description", "")
                body = mem.get("body", "")
                if desc and body:
                    self.write_memory_file(name, mem_type, desc, body)
                    count += 1
            if count:
                print(f"\n\033[33m[Memory: extracted {count} new memories]\033[0m\n")
        except Exception:
            pass

    def consolidate_memories(self):
        """Merge duplicate/stale memories. Triggered when file count ≥ threshold."""
        files = self.list_memory_files()
        if len(files) < self.CONSOLIDATE_THRESHOLD:
            return
        catalog = "\n\n".join(
            f"## {f['filename']}\nname: {f['name']}\ndescription: {f['description']}\ntype: {f['type']}\n{f['body']}"
            for f in files
        )
        prompt = (
            "Consolidate the following memory files. Rules:\n"
            "1. Merge duplicates into one\n"
            "2. Remove outdated/contradicted memories\n"
            "3. Keep the total under 15 memories\n"
            "4. Preserve important user preferences above all\n"
            "Return a JSON array. Each item: {name, type, description, body}.\n\n"
            f"{catalog}"
        )
        try:
            response = self.client.messages.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=8000,
            )
            text = self.extract_text(response.content).strip()
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if not match:
                return
            items = json.loads(match.group())
            # validate before touching any file
            if not isinstance(items, list):
                return
            valid = [
                m
                for m in items
                if isinstance(m, dict) and m.get("description") and m.get("body")
            ]
            if not valid:
                return
            # write new files first
            new_files = set()
            for mem in valid:
                path = self.write_memory_file(
                    mem.get("name", f"memory_{int(time.time())}"),
                    mem.get("type", "user"),
                    mem["description"],
                    mem["body"],
                )
                new_files.add(path.name)
            # then delete old files not in the new set
            for f in self.memory_dir.glob("*.md"):
                if f.name != "MEMORY.md" and f.name not in new_files:
                    f.unlink()
            self._rebuild_index()
            print(
                f"\n\033[33m[Memory: consolidated {len(files)} → {len(new_files)} memories]\033[0m\n"
            )
        except Exception:
            pass
