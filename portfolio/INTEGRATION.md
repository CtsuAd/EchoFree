# Portfolio integration

The [card fragment](card.html) follows the [portfolio](https://ctsuad.github.io/#echofree) layout. The [preview](echofree-preview.png) is a screenshot of the working player.

1. In `CtsuAd/EchoFree`, publish only the **contents** of `site/` at the root of the `gh-pages` branch. Keep `audio/` and all relative module paths together.
2. Check the [player](https://ctsuad.github.io/EchoFree/) and [source repository](https://github.com/CtsuAd/EchoFree) before updating the portfolio.
3. Place `echofree-preview.png` next to the portfolio's `index.html`. Update the section with ID `echofree` after WaveLab, before the closing `</main>`. Keep a single copy. The fragment has no scripts or buttons, so the existing chart controls keep their behavior.
4. If images live in another directory, change the image path. Check desktop and narrow layouts, the preview link, both text links and the existing WaveLab controls.

For a local preview, serve the `portfolio` directory by HTTP and open `preview.html`. The preview uses a small standalone stylesheet. The links point to the public destinations.
