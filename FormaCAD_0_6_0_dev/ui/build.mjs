import {build} from "esbuild";
await build({entryPoints:["src/main.jsx"],bundle:true,minify:true,format:"esm",outfile:"../web/app.js"});
