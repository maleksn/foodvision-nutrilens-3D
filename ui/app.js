const $ = (id) => document.getElementById(id);
const defaults = { names: ["cooked rice", "yellow rice", "rice"], density: "" };
let recipe =
  JSON.parse(localStorage.getItem("nutrilensRecipe") || "null") || defaults;
const photos = { full: null, empty: null };
let selectedPage,
  busy = false,
  session = null;
function el(tag, text = "", cls = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  return node;
}
function error(message = "") {
  $("error").textContent = message;
  $("error").hidden = !message;
  if (message) $("error").scrollIntoView({ block: "nearest" });
}
function page(id) {
  error();
  selectedPage = id;
  for (const s of document.querySelectorAll("section")) s.hidden = s.id !== id;
  for (const b of document.querySelectorAll("nav button"))
    b.classList.toggle("on", b.dataset.page === id);
  if (id === "recipe") edit(recipe);
  if (id === "history") historyList();
  scrollTo(0, 0);
}
document
  .querySelectorAll("[data-page]")
  .forEach((b) => (b.onclick = () => page(b.dataset.page)));
function edit(r) {
  $("names").value = r.names.join("\n");
  $("density").value = r.density;
}
function summary() {
  $("current").textContent = recipe.names.join(", ");
  $("current").title = $("current").textContent;
  $("rho").textContent = recipe.density
    ? recipe.density + " g/mL · Manual"
    : "Automatic density by food";
}
$("rice").onclick = () => edit(defaults);
$("recipeForm").onsubmit = (e) => {
  e.preventDefault();
  const names = $("names")
    .value.split(/[,،\n]/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (!names.length) return error("Add at least one English food name.");
  recipe = { names, density: $("density").value };
  localStorage.setItem("nutrilensRecipe", JSON.stringify(recipe));
  summary();
  page("setup");
};
function setPhoto(key, file, demo = false) {
  const prev = photos[key];
  if (prev && !prev.demo) URL.revokeObjectURL(prev.url);
  photos[key] = file
    ? { file, demo, url: demo ? "/sample/" + key : URL.createObjectURL(file) }
    : null;
  draw();
}
function draw() {
  const paired = $("model").value === "dav2";
  $("method").textContent = paired
    ? "Two photos · Four orientations per photo. Uses the empty plate to estimate depth."
    : "One photo · Estimates depth from the exposed plate. No reference image is used.";
  $("photos").classList.toggle("single", !paired);
  $("photos").replaceChildren();
  $("sample").hidden = !photos.full?.demo || (paired && !photos.empty?.demo);
  for (const key of paired ? ["empty", "full"] : ["full"]) {
    const title = key === "full" ? "Full plate" : "Empty plate",
      entry = photos[key];
    const div = el("div", "", "photo"),
      btn = el("button"),
      input = el("input");
    input.type = "file";
    input.accept = "image/jpeg,image/png,image/webp";
    input.hidden = true;
    input.id = "pick-" + key;
    input.onchange = () => {
      if (input.files.length) setPhoto(key, input.files[0]);
    };
    btn.type = "button";
    btn.setAttribute("aria-label", "Choose " + title);
    btn.onclick = () => input.click();
    btn.ondragover = (e) => e.preventDefault();
    btn.ondrop = (e) => {
      e.preventDefault();
      const f = e.dataTransfer.files[0];
      if (f?.type.startsWith("image/")) setPhoto(key, f);
    };
    if (entry) {
      const img = el("img");
      img.src = entry.url;
      img.alt = title;
      btn.append(img);
      btn.className = "has";
    } else btn.append(el("span", "＋  Choose photo"));
    btn.append(el("b", title));
    const row = el("div", "", "row"),
      change = el("button", entry ? "Replace" : "Browse", "link");
    change.type = "button";
    change.onclick = () => input.click();
    row.append(el("span", entry?.file.name || "Drop a photo here"), change);
    div.append(input, btn, row);
    $("photos").append(div);
  }
}
function demo(reset) {
  if (reset) {
    recipe = defaults;
    summary();
    $("model").value = "dav2";
    $("diameter").value = 18;
    $("focal").value = 23;
  }
  for (const key of ["empty", "full"])
    setPhoto(key, { name: key + "_plate.jpg" }, true);
  error();
}
$("clear").onclick = () => {
  setPhoto("empty", null);
  setPhoto("full", null);
  error();
};
$("demo").onclick = () => demo(true);
$("model").onchange = draw;
async function api(path, config) {
  const response = await fetch(path, config);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw Error(
      typeof body.detail === "string"
        ? body.detail
        : "Could not complete the request. Check the inputs and local server.",
    );
  }
  return response.json();
}
$("analysis").onsubmit = async (e) => {
  e.preventDefault();
  if (busy) return page("progress");
  const paired = $("model").value === "dav2";
  if (!photos.full || (paired && !photos.empty))
    return error("Choose all required photos first.");
  if (paired && photos.full.demo !== photos.empty.demo)
    return error(
      "Replace both demo photos with your own pair, or load the complete rice demo.",
    );
  const data = new FormData();
  data.set("model", $("model").value);
  data.set("diameter", $("diameter").value);
  data.set("recipe", recipe.names.join(","));
  if (recipe.density) data.set("density", recipe.density);
  if ($("focal").value) data.set("focal", $("focal").value);
  $("start").disabled = true;
  try {
    for (const key of paired ? ["full", "empty"] : ["full"]) {
      const p = photos[key];
      const file = p.demo ? await (await fetch(p.url)).blob() : p.file;
      data.set(key === "full" ? "meal" : "reference", file, p.file.name);
    }
    const job = await api("/runs", { method: "POST", body: data });
    poll(job.id);
  } catch (err) {
    error(err.message);
  } finally {
    $("start").disabled = false;
  }
};
const steps = {
  queued: "Preparing photos",
  loading: "Loading models",
  detecting: "Locating food · Grounding DINO",
  segmenting: "Selecting food · SAM 2.1",
  depth: "Estimating depth",
  empty: "Empty plate depth",
  full: "Full plate depth",
  integrating: "Calculating volume and mass",
};
async function poll(id) {
  if (busy) return page("progress");
  busy = true;
  $("start").textContent = "View active analysis →";
  page("progress");
  const start = Date.now();
  try {
    for (;;) {
      const s = await api("/runs/" + id);
      if (s.step === "done") {
        if (selectedPage === "progress") show(s);
        else if (selectedPage === "history") historyList();
        else error("Analysis finished. Open History to see the result.");
        break;
      }
      $("step").textContent =
        steps[s.step] +
        (["empty", "full"].includes(s.step) ? " · " + s.rotation + "/4" : "");
      $("clock").textContent =
        Math.floor((Date.now() - start) / 1000) + " s elapsed";
      await new Promise((r) => setTimeout(r, 1200));
    }
  } catch (err) {
    page("setup");
    error(err.message);
  } finally {
    busy = false;
    $("start").textContent = "Start analysis →";
  }
}
const url = (s, key) => "/files/" + s.id + "/" + key + ".jpg";
async function historyList() {
  try {
    const data = await api("/runs");
    $("runs").replaceChildren();
    if (data.running) {
      const btn = el("button", "View running analysis →", "link");
      btn.onclick = () => poll(data.running);
      $("runs").append(btn);
    }
    if (!data.rows.length)
      $("runs").append(el("p", "Completed runs will appear here."));
    for (const s of data.rows) {
      const b = el("button", "", "historyRow");
      if (s.total) {
        const img = el("img");
        img.src = url(s, "estimate");
        img.alt = "";
        b.append(img);
      }
      b.append(
        el("span", s.created.replace("T", " ")),
        el(
          "span",
          s.inputs.model === "dav2" ? "Depth Anything V2" : "Metric3D",
        ),
        el("span", s.inputs.diameter + " cm"),
        el(
          "strong",
          s.status === "success" ? s.total.weight_g + " g" : s.status,
        ),
        el("span", "Open ↗", "link"),
      );
      b.onclick = async () => show(await api("/runs/" + s.id));
      $("runs").append(b);
    }
  } catch (err) {
    error(err.message);
  }
}
function describe(a, s) {
  const k = a.key,
    r = s.result,
    c = r.calibration || {};
  if (k === "estimate")
    return [
      "Final estimate",
      r.status === "success"
        ? "Volume × bulk density gives the estimated mass. Labels show rounded values."
        : "Geometry check failed. Do not use these estimates.",
    ];
  if (k === "full" || k === "empty")
    return [
      k === "full" ? "Full plate input" : "Empty plate input",
      "Input photo after correcting camera orientation.",
    ];
  if (k === "grounding")
    return [
      "Grounding DINO",
      "Text prompt: " +
        s.prompt +
        "\nDetected boxes before filtering: " +
        (a.detections
          .map((d) => d.label + " (" + (d.score * 100).toFixed(1) + "%)")
          .join(", ") || "None"),
    ];
  if (k === "segmentation")
    return [
      "SAM 2.1 · Selection",
      "Colored regions are the selected food masks. " +
        a.labels
          .map(
            (label, i) =>
              label + " · " + a.pixels[i].toLocaleString() + " pixels",
          )
          .join(" / "),
    ];
  const [role, stage] = k.split("_"),
    name = role === "empty" ? "Empty" : "Full";
  if (stage === "rim")
    return [
      name + " · Rim fitting",
      "Cyan marks the fitted circle. Green shows the " +
        a.samples.toLocaleString() +
        " samples used to fit its plane. Radius ≈ " +
        a.radius_px +
        " px." +
        (role === "empty" && c.cavity_depth_cm
          ? " Estimated central depth " + c.cavity_depth_cm.toFixed(3) + " cm."
          : ""),
    ];
  const fused = stage === "depth",
    model = s.inputs.model === "dav2" ? "Depth Anything V2" : "Metric3D";
  const note = !fused
    ? "Rotated back to the original view. Scale factor " +
      (c[role]?.scales[Number(stage) / 90]?.toFixed(4) || "unavailable") +
      "."
    : s.inputs.model === "dav2"
      ? "Mean of four independently calibrated maps."
      : "Calibrated single-view depth.";
  return [
    name + " · " + (fused ? "Depth map" : stage + "°"),
    model +
      " · " +
      note +
      " Bright is near (" +
      a.near_cm +
      " cm), dark is far (" +
      a.far_cm +
      " cm). Each image uses its own 1–99% depth range.",
  ];
}
function show(s) {
  session = s;
  page("result");
  const r = s.result,
    ok = r.status === "success",
    c = r.calibration || {};
  $("title").textContent = ok ? "Portion estimate" : "Analysis needs review";
  $("runid").textContent =
    s.created.replace("T", "  ") +
    "  /  " +
    (s.inputs.model === "dav2" ? "DEPTH ANYTHING V2" : "METRIC3D");
  $("summary").replaceChildren();
  if (ok) {
    const mass = r.total_meal.weight_g,
      vol = r.items.reduce((v, i) => v + i.bulk_volume_cm3, 0);
    for (const [label, value] of [
      ["Mass", mass + " g"],
      ["Volume", vol.toFixed(1) + " mL"],
      ["Dish depth", c.cavity_depth_cm?.toFixed(2) + " cm"],
      ["Energy", r.total_meal.calories + " kcal"],
    ]) {
      const m = el("div");
      m.append(el("small", label.toUpperCase()), el("strong", value));
      $("summary").append(m);
    }
  } else {
    $("summary").append(
      el(
        "span",
        [r.status, r.image, r.reason || r.calibration?.status, r.message]
          .filter(Boolean)
          .join(" · "),
      ),
      el(
        "span",
        "Check food names, model weights and rim visibility. Use clear, overhead photos of the same plate.",
      ),
    );
  }
  $("gallery").hidden = !s.images.length;
  $("stages").replaceChildren();
  const ranked = [
    "estimate",
    "full",
    "empty",
    "grounding",
    "segmentation",
    "empty_rim",
    "full_rim",
    "empty_depth",
    "full_depth",
  ];
  const rank = (a) => (ranked.includes(a.key) ? ranked.indexOf(a.key) : 99);
  for (const a of s.images.slice().sort((a, b) => rank(a) - rank(b))) {
    const [title, note] = describe(a, s),
      btn = el("button"),
      img = el("img");
    img.src = url(s, a.key);
    img.alt = "";
    btn.append(img, el("span", title));
    btn.onclick = () => {
      for (const b of $("stages").children) b.classList.toggle("on", btn === b);
      $("caption").textContent = title;
      $("detail").textContent = note;
      $("shown").src = img.src;
      $("download").href = img.src;
    };
    $("stages").append(btn);
  }
  $("stages").firstChild?.click();
  $("stages").scrollTop = 0;
  const report = $("report"),
    link = el("a", "↓ Download JSON report");
  link.href = "/files/" + s.id + "/report.json";
  link.download = "report.json";
  report.replaceChildren(
    el("h2", "Run details"),
    el(
      "p",
      s.inputs.recipe.join(", ") +
        " · " +
        s.inputs.diameter +
        " cm diameter · " +
        (s.inputs.focal || c.focal_length_35mm || "Auto") +
        " mm equivalent",
    ),
  );
  if (ok)
    for (const [i, item] of r.items.entries()) {
      const a = el("a", "Download mask " + (i + 1));
      a.href = "/files/" + s.id + "/mask-" + (i + 1) + ".png";
      a.download = "mask.png";
      report.append(
        el("strong", item.label + " · " + item.weight_g + " g"),
        el(
          "p",
          item.volume_above_cm3 +
            " mL above rim + " +
            item.cavity_volume_cm3 +
            " mL in dish · " +
            item.density_g_cm3 +
            " g/mL · " +
            ((item.below_floor_fraction ?? 0) * 100).toFixed(2) +
            "% below modeled floor",
        ),
        a,
      );
    }
  report.append(el("p", "Saved in local_runs/" + s.id + "/"), link);
}
let factor = 1,
  drag;
const pan = $("pan"),
  large = $("large");
function scale(value) {
  const ratio = Math.min(
    pan.clientWidth / large.naturalWidth,
    pan.clientHeight / large.naturalHeight,
  );
  if (!isFinite(ratio)) return;
  const x = (pan.scrollLeft + pan.clientWidth / 2) / pan.scrollWidth,
    y = (pan.scrollTop + pan.clientHeight / 2) / pan.scrollHeight;
  factor = Math.max(1, Math.min(12, value));
  large.style.width = large.naturalWidth * ratio * factor + "px";
  pan.scrollTo(
    x * pan.scrollWidth - pan.clientWidth / 2,
    y * pan.scrollHeight - pan.clientHeight / 2,
  );
  $("fit").textContent = factor === 1 ? "Fit" : Math.round(factor * 100) + "%";
}
$("zoom").onclick = $("picture").onclick = () => {
  $("modal").showModal();
  $("zoomTitle").textContent = $("caption").textContent;
  large.onload = () => scale(1);
  large.src = $("shown").src;
};
$("fit").onclick = () => scale(1);
$("plus").onclick = () => scale(factor * 1.5);
$("minus").onclick = () => scale(factor / 1.5);
$("close").onclick = () => $("modal").close();
pan.onwheel = (e) => {
  e.preventDefault();
  scale(factor * (e.deltaY < 0 ? 1.2 : 1 / 1.2));
};
pan.onpointerdown = (e) => {
  drag = [e.clientX + pan.scrollLeft, e.clientY + pan.scrollTop];
  pan.setPointerCapture(e.pointerId);
};
pan.onpointermove = (e) => {
  if (drag) pan.scrollTo(drag[0] - e.clientX, drag[1] - e.clientY);
};
pan.onlostpointercapture = () => (drag = null);
summary();
demo(false);
page("setup");
api("/runs")
  .then((d) => {
    if (d.running) poll(d.running);
  })
  .catch((e) => error(e.message));
