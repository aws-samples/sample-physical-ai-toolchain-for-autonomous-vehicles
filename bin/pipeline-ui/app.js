// The UI page's entry (modules: js/, UI_MODULES in server.py). Data goes into the page as textContent or attributes,
// never as an HTML string. Only graphs.js uses the bundled libraries' globals. Only a state's owner module changes it.
import {start} from "./js/router.js";

start();
