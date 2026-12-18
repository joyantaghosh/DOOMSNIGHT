# PromptGuard frontend

The four pages use plain HTML, CSS and JavaScript. No Node build is required.
Start the server from the repository root as described in [the setup guide](../readme.md).
FastAPI maps /static/ to this folder. Use the HTTP routes below so relative
API requests reach the backend. Opening the HTML files directly will not work.

| Route | File | Purpose |
| --- | --- | --- |
| `/` | `index.html` | Overview and firewall status |
| `/playground` | `playground.html` | Prompt entry and sensitivity |
| `/analyzed` | `analyzed.html` | Inspection report and response comparison |
| `/database` | `database.html` | Session logs and baseline results |

styles.css controls shared layout. gradient.js and lava.js manage animations.
api.js handles provider settings. Keys live in tab session storage and are
sent through the backend for cloud requests. Use Offline Demo for local tests.
Refresh after editing. Update the stylesheet query version if caches persist.
