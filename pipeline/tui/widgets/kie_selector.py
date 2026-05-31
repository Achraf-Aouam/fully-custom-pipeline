from typing import List, Optional

from textual.widgets import Select


class KieSelector(Select):
    def __init__(self, **kwargs):
        super().__init__([], prompt="Select KIE template", **kwargs)

    def set_templates(
        self,
        templates: list[dict],
        local_presets: Optional[List[dict]] = None,
    ) -> None:
        options = []
        for template in templates:
            name = template.get("name") if isinstance(template, dict) else None
            if name:
                options.append((name, name))
        # Append local-only presets with 📂 prefix
        for preset in local_presets or []:
            name = preset.get("name") if isinstance(preset, dict) else None
            if name:
                options.append((f"📂 {name}", f"__local__:{name}"))
        options.append(("Custom", "__custom__"))
        self.set_options(options)
        if options and self.value is None:
            self.value = options[0][1]
