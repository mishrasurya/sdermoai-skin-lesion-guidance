(() => {
  const input = document.getElementById("image");
  const drop = document.getElementById("dropzone");
  const preview = document.getElementById("preview");
  const nextBtn = document.getElementById("next-btn");
  const backBtn = document.getElementById("back-btn");
  const resetBtn = document.getElementById("reset-btn");
  const err1 = document.getElementById("error-1");
  const err3 = document.getElementById("error-3");
  const ALLOWED = ["jpg", "jpeg", "png"];
  let file = null;
  let fileUrl = null;
  let step = 1;
  let busy = false;

  function showStep(n) {
    step = n;
    document.querySelectorAll("[data-panel]").forEach(p => { p.hidden = Number(p.dataset.panel) !== n; });
    document.querySelectorAll("#stepper .step").forEach(s => {
      const k = Number(s.dataset.step);
      s.classList.toggle("active", k === n);
      s.classList.toggle("done", k < n);
    });
    if (n === 2 && file) {
      document.getElementById("selected-thumb").src = fileUrl;
      document.getElementById("selected-name").textContent = file.name;
    }
    backBtn.hidden = n === 1 || n === 3;
    nextBtn.hidden = n === 3;
    nextBtn.innerHTML = n === 1
      ? 'Next: Skin Profile <svg class="icon icon-sm"><use href="#i-right"/></svg>'
      : 'Analyze image <svg class="icon icon-sm"><use href="#i-right"/></svg>';
    nextBtn.disabled = n === 1 && !file;
    updateReset();
  }

  function updateReset() {
    resetBtn.hidden = busy || (step === 1 && !file);
  }

  function fail(box, msg) { box.textContent = msg; box.hidden = false; }

  function setFile(f) {
    err1.hidden = true;
    if (!f) return;
    const ext = (f.name.split(".").pop() || "").toLowerCase();
    if (!ALLOWED.includes(ext)) return fail(err1, "Only JPG and PNG images are allowed.");
    if (f.size > window.MAX_MB * 1024 * 1024) return fail(err1, `File is too large. Maximum size is ${window.MAX_MB} MB.`);
    if (fileUrl) URL.revokeObjectURL(fileUrl);
    file = f;
    fileUrl = URL.createObjectURL(f);
    document.getElementById("preview-img").src = fileUrl;
    document.getElementById("file-name").textContent = f.name;
    document.getElementById("file-size").textContent = `${(f.size / 1024).toFixed(0)} KB`;
    drop.hidden = true;
    preview.hidden = false;
    nextBtn.disabled = false;
    updateReset();
  }

  function clearFile() {
    if (fileUrl) URL.revokeObjectURL(fileUrl);
    file = null;
    fileUrl = null;
    input.value = "";
    err1.hidden = true;
    preview.hidden = true;
    drop.hidden = false;
    nextBtn.disabled = true;
    updateReset();
  }

  function startOver() {
    clearFile();
    document.querySelectorAll("[data-panel='2'] select").forEach(s => { s.value = ""; });
    err3.hidden = true;
    document.getElementById("analyzing").hidden = false;
    showStep(1);
    drop.focus();
  }

  input.addEventListener("change", () => setFile(input.files[0]));
  drop.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", e => setFile(e.dataTransfer.files[0]));
  document.getElementById("replace-btn").addEventListener("click", () => input.click());
  document.getElementById("change-btn").addEventListener("click", () => showStep(1));
  resetBtn.addEventListener("click", startOver);
  backBtn.addEventListener("click", () => showStep(step - 1));

  nextBtn.addEventListener("click", async () => {
    if (step === 1) return showStep(2);
    busy = true;
    showStep(3);
    err3.hidden = true;
    document.getElementById("analyzing").hidden = false;

    const data = new FormData();
    data.append("image", file);
    document.querySelectorAll("[data-panel='2'] select").forEach(s => data.append(s.name, s.value));
    try {
      const res = await fetch("/api/analyze", { method: "POST", body: data });
      let body;
      try { body = await res.json(); } catch { body = { ok: false, error: `Server error (${res.status}).` }; }
      if (!body.ok) throw new Error(body.error);
      window.location.href = body.url;
    } catch (e) {
      busy = false;
      document.getElementById("analyzing").hidden = true;
      fail(err3, `Analysis failed: ${e.message}`);
      backBtn.hidden = false;
      updateReset();
    }
  });

  showStep(1);
})();
