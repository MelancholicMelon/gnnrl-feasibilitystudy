for (const button of document.querySelectorAll("[data-replay]")) {
  const image = document.getElementById(button.dataset.replay);
  button.addEventListener("click", () => {
    const playing = button.getAttribute("aria-pressed") === "true";
    image.src = playing ? button.dataset.poster : button.dataset.gif;
    button.setAttribute("aria-pressed", String(!playing));
    button.textContent = playing ? "Play GIF" : "Stop GIF";
  });
}

for (const button of document.querySelectorAll("[data-copy]")) {
  if (!navigator.clipboard) {
    button.hidden = true;
    continue;
  }
  let reset;
  button.addEventListener("click", async () => {
    const code = button.parentElement.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = "Selected";
    }
    clearTimeout(reset);
    reset = setTimeout(() => { button.textContent = "Copy"; }, 1800);
  });
}
