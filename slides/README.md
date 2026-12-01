# Semester 1 deck generator

`build.js` builds the deck "BTP Semester 1 - Fair Dispatch and World Model.pptx" with pptxgenjs.
It expects an `img/` folder next to it holding the figures it names: the earlier deck's media
(image-*.png, map.jpg) and outputs/wm3/stage7b/{44_market,44_simulator,46_gain,46_collapse,46_training}.png.
`sizes.json` lists each image's pixel size so figures keep their aspect ratio.

    npm install pptxgenjs@3.12.0 jszip
    node build.js deck.pptx

Placeholder slides (marked PLACEHOLDER) are for the CCD season results (scripts/50_ccd_report.py)
and the 105M v3 driver policy (outputs/wm3/stage7b, drv3_100m).
