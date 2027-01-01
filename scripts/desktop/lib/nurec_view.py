"""Open a NuRec USDZ in Isaac Sim through a .usda root stage (nurec-view).

Run it as a file: with the script on stdin, the EULA prompt reads the EOF and quits. nurec-view asks the operator to
accept the EULA, then passes OMNI_KIT_ACCEPT_EULA=YES.
"""

import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": False})

import omni.usd  # noqa: E402  (the import must come after SimulationApp)

omni.usd.get_context().open_stage(sys.argv[1])
while app.is_running():
    app.update()
app.close()
