/*
 * The whole page. It draws what src/view.py answers and sends back questions.
 * It knows nothing about Streamlit: a host calls the default export with
 *   parentElement    where to draw
 *   data             the latest answer, or null
 *   setStateValue    called as setStateValue("ask", question)
 * and calls it again whenever there is a new answer.
 */

const LETTER = { soft: "S", medium: "M", hard: "H" };
const COLOUR = { soft: "#ff5b4d", medium: "#ffd02e", hard: "#f5f5f2" };
const CAUTION = "#ffb000";
const COLOURS = [["midnight", "#1c2150", "#5ce6d2"], ["carbon", "#26282d", "#6cc0ff"], ["plum", "#3a1a47", "#7fd4ff"], ["green", "#0a3a2c", "#79c6ff"]];
const SPEEDS = [["Slow", 0.12], ["Normal", 0.4], ["Fast", 1]];      // leader laps per second
const PIT_IN = 0.965, PIT_OUT = 0.035;                              // where the pit lane leaves and joins
const SHORT_ROWS = 7;

const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const cap = s => s[0].toUpperCase() + s.slice(1);
const pct = v => (v > 0 && v < 0.005 ? "under 1%" : `${Math.round(v * 100)}%`);
const ord = n => n + (n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th");
const range = (a, b) => (a === b ? ord(a) : `${ord(a)} to ${ord(b)}`);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const list = a => (a.length < 2 ? a.join("") : `${a.slice(0, -1).join(", ")} and ${a.at(-1)}`);
const opts = (rows, chosen) => rows.map(([v, t]) =>
  `<option value="${esc(v)}"${String(v) === String(chosen) ? " selected" : ""}>${esc(t)}</option>`).join("");

/** A tyre seen from the side: the sidewall band carries the colour, the letter repeats it. */
const tyre = (c, cls = "tyre", i = 0) => `<svg class="${cls}" style="--i:${i}" viewBox="0 0 40 40" role="img" aria-label="${c}">
  <circle cx="20" cy="20" r="19.5" fill="#0b0b0f"/><circle cx="20" cy="20" r="15" fill="none" stroke="${COLOUR[c]}" stroke-width="5" stroke-dasharray="37 10.1" stroke-dashoffset="-5"/>
  <text x="20" y="26.5" text-anchor="middle" font-size="19" font-weight="700" fill="${COLOUR[c]}">${LETTER[c]}</text></svg>`;

const planName = stops => !stops.length ? "Stay out"
  : `${stops.length} stop${stops.length > 1 ? "s" : ""}: ${stops.map(([lap, c]) => `lap ${lap} ${c}`).join(", ")}`;
const headline = stops => !stops.length ? "Stay out to the flag"
  : stops.length === 1 ? `Pit on lap ${stops[0][0]} for ${stops[0][1]}s`
    : `Stop ${["twice", "three times", "four times"][stops.length - 2]}, on laps ${list(stops.map(s => s[0]))}`;

const SHELL = `
<div class="wrap bar">
  <h1>Race Strategy Simulator</h1>
  <button data-mode="next" hidden>Next race</button><button data-mode="real">Real races</button><button data-mode="own">Your own race</button>
  <button data-go="accuracy">How accurate is it?</button>
  <div class="colours" role="group" aria-label="Page colour">${COLOURS.map(([n, a, b]) => `<button data-colour="${n}" aria-label="${cap(n)}" title="${cap(n)}"><i style="--a:${a};--b:${b}"></i></button>`).join("")}</div>
</div>
<div class="wrap ask"></div>
<div class="stage">
  <div class="wait" role="status">Simulating the race</div>
  <div class="wrap">
    <div class="grid">
      <div class="verdict"></div>
      <div class="map"><canvas role="img" aria-label="Map of the circuit with every car on it"></canvas>
        <button class="play onmap" data-play></button><div class="now"><b></b><span></span></div><p class="nomap note" hidden>There is no map of this circuit yet. The running order and the lap chart still play the race.</p><div class="flag" hidden></div><div class="ghostline"></div></div>
      <div><div class="towertop"><button class="ghosted" data-tower>Show all cars</button></div>
        <ol class="tower" aria-label="Running order"></ol><ol class="story small"></ol></div>
    </div>
    <div class="controls"></div>
    <div class="laps"></div>
  </div>
</div>
<div class="wrap forecast"></div>
<div class="wrap compare"></div>
<div class="wrap section builder"></div>
<div class="wrap section accuracy"></div>
<footer class="foot"><div class="wrap"><p class="note">
  This website is unofficial and is not associated in any way with the Formula 1 companies. F1, FORMULA ONE, FORMULA 1 and
  GRAND PRIX are trade marks of Formula One Licensing B.V. Race data and circuit outlines are adapted from
  <a href="https://openf1.org" target="_blank" rel="noopener">OpenF1</a>, CC BY-NC-SA 4.0.
  <a href="https://github.com/rshambhavipillai/f1-strategy-sim" target="_blank" rel="noopener">Source code</a>
</p></div></footer>
<div class="tip" hidden></div>`;

class Page {
  constructor(root) {
    this.root = root;
    root.className = "app";
    root.innerHTML = SHELL;
    let saved; try { saved = localStorage.getItem("colour"); } catch { /* storage is blocked */ }
    this.paintIn(saved);
    this.calm = matchMedia("(prefers-reduced-motion: reduce)");
    this.speed = 0.4; this.sim = 0; this.plan = 0; this.ghost = -1; this.t = 0; this.playing = false;
    this.draft = null; this.short = true; this.open = {};
    this.canvas = this.$("canvas"); this.ctx = this.canvas.getContext("2d");
    root.addEventListener("click", e => this.click(e));
    root.addEventListener("change", e => this.change(e));
    root.addEventListener("toggle", e => { if (e.target.dataset?.d) this.open[e.target.dataset.d] = e.target.open; }, true);
    root.addEventListener("pointermove", e => this.hover(e));
    root.addEventListener("pointerleave", () => { this.$(".tip").hidden = true; });
    this.sizes = new ResizeObserver(() => { if (this.d) { this.fit(); this.chart(); this.paint(true); } });
    this.sizes.observe(this.$(".map"));
    // The sentence and the map labels are measured in the page's own font.
    document.fonts?.load?.("650 30px Saira").then(() => this.hugAll(), () => {});
  }
  paintIn(name) {
    const chosen = COLOURS.some(c => c[0] === name) ? name : COLOURS[0][0], root = this.root;
    root.dataset.colour = chosen;
    for (const b of root.querySelectorAll("[data-colour]")) b.setAttribute("aria-pressed", b.dataset.colour === chosen);
    const css = getComputedStyle(root);                               // the map is a canvas, so it needs the values
    this.c = Object.fromEntries(["you", "onyou", "paper", "deep", "road", "edge", "pit"].map(k => [k, css.getPropertyValue(`--${k}`).trim()]));
    if (this.now) this.paint(true);
  }
  $(s) { return this.root.querySelector(s); }

  /* ---------- questions and answers ---------- */
  ask(change) {
    this.id = (this.id || this.d.id || 0) + 1;
    const next = this.pending = { ...(this.pending || this.d.ask), ...change, id: this.id };
    this.pause();
    this.root.classList.add("busy");
    this.$(".wait").textContent = `Simulating ${next.sims.toLocaleString("en")} races for each plan`;
    this.send(next);
  }
  show(d) {
    if (this.id && d.id !== this.id) return;                          // an answer to an older question
    this.pending = null;
    this.root.classList.remove("busy");
    const key = JSON.stringify([d.id, d.ask]), fresh = key !== this.seen, first = !this.seen;
    if (!fresh) return;
    const was = this.d;
    this.seen = key; this.d = d;
    this.sim = 0; this.plan = 0; this.ghost = d.plans.length > 1 ? 1 : -1;
    const own = d.plans.findIndex(p => p.yours);
    const samePlan = was && JSON.stringify(was.ask.plan) === JSON.stringify(d.ask.plan);
    if (own > 0 && !samePlan) { this.plan = own; this.ghost = 0; }
    if (!samePlan || !this.draft || was.lap !== d.lap || was.laps !== d.laps || was.ask.driver !== d.ask.driver)
      this.draft = (d.ask.plan || d.plans[0]?.stops || []).map(s => [...s]);
    this.question(); this.verdict(); this.forecast(); this.compare(); this.builder();
    if (first) this.accuracy();
    this.fit(); this.load();
    if (!this.calm.matches && d.replays.length) this.play();
  }

  question() {
    const { d } = this, a = d.ask, me = d.cars[d.you];
    this.$("[data-mode=next]").hidden = !d.coming.length;
    for (const b of this.root.querySelectorAll("[data-mode]")) b.setAttribute("aria-pressed", b.dataset.mode === a.mode);
    const sel = (k, rows, v, label) => `<select data-ask="${k}" aria-label="${label}">${opts(rows, v)}</select>`;
    const nums = (x, y, f = v => v) => Array.from({ length: y - x + 1 }, (_, i) => [x + i, f(x + i)]);
    const left = d.laps - d.lap + 1, pos = d.you + 1;
    const common = `<div class="fields">
      <label>Chance of a safety car: ${d.sc}%<input type="range" min="0" max="100" step="5" value="${d.sc}" data-ask="sc"></label>
      <label>Simulated races for each plan${sel("sims", [200, 500, 1000, 2000].map(n => [n, n.toLocaleString("en")]), a.sims, "Simulated races")}</label>`;
    const share = d.link ? `<button class="ghosted share" data-share>Copy link</button>` : "";
    let s;
    if (a.mode === "next") {
      const day = new Date(`${d.next.date}T12:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "long", timeZone: "UTC" });
      const from = { you: "The grid is the one you set.", qualifying: "The grid is the qualifying result, before any penalties.", pace: "Qualifying hasn't been run, so cars line up by their usual pace, give or take a few places." }[d.next.gridFrom];
      s = `<p class="sentence">${sel("race", d.coming.map(r => [r.slug, r.title]), a.race, "Race")} is on ${day}. ${
        sel("driver", d.cars.map(c => [c.name, `${c.name}, ${c.team}`]).sort((x, y) => x[1].localeCompare(y[1])), a.driver, "Driver")} starts ${
        sel("start", nums(1, d.cars.length, ord), pos, "Grid position")} on ${
        sel("compound", Object.keys(LETTER).map(c => [c, c]), a.compound, "Starting tyres")} tyres</p>
      <div class="under"><p class="state">${from} Pace is from ${esc(d.next.basis)}.${d.next.typical ? " There is no recent race here to learn from, so tyre wear and pit stop time are averages of the other circuits." : ""}</p>${share}
      <details class="more" data-d="set"${this.open.set ? " open" : ""}><summary>Simulation settings</summary>${common}</div></details>
      <details class="more" data-d="grid"${this.open.grid ? " open" : ""}><summary>Set the starting grid</summary>
        <p class="note">Pick a driver for a place and the two swap. Then use the grid.</p>
        <div class="gridset">${d.cars.map((c, i) => `<label>${ord(i + 1)}<select data-slot="${i}">${opts(d.cars.map(x => [x.name, x.name]), c.name)}</select></label>`).join("")}</div>
        <div class="acts" style="margin-top:12px"><button class="ghosted" data-grid="use">Use this grid</button>${
          a.grid || a.start ? `<button class="ghosted" data-grid="reset">Back to the expected grid</button>` : ""}</div></details></div>`;
    } else if (a.mode === "real") {
      s = `<p class="sentence">After lap ${sel("done", nums(...d.doneRange), a.done, "Laps completed")} of ${
        sel("race", d.races.map(r => [r.slug, r.title]), a.race, "Race")}, you call the strategy for ${
        sel("driver", d.cars.map(c => [c.name, `${c.name}, ${c.team}`]), a.driver, "Driver")}</p>
      <div class="under"><p class="state">${esc(me.name)} is ${ord(pos)}${d.you ? `, ${me.gap.toFixed(1)} s behind the leader,` : ""} on ${me.compound} tyres that are ${
        me.age} lap${me.age === 1 ? "" : "s"} old. ${left} laps to go.</p>${share}
      <details class="more" data-d="set"${this.open.set ? " open" : ""}><summary>Simulation settings</summary>${common}</div></details></div>`;
    } else {
      s = `<p class="sentence">It's lap ${sel("lap", nums(1, d.laps - 1), a.lap, "Current lap")} of ${d.laps} at ${
        sel("track", d.tracks.map(t => [t, t]), a.track, "Track")}. You are ${sel("position", nums(1, 22, ord), a.position, "Position")}${
        a.position > 1 ? `, <input type="number" data-ask="gap" min="0" max="150" step="0.5" value="${a.gap}" aria-label="Gap to the leader in seconds"> s behind the leader,` : ""} on ${
        sel("compound", Object.keys(LETTER).map(c => [c, c]), a.compound, "Tyres fitted")} tyres that are ${
        sel("age", nums(0, 80), a.age, "Tyre age in laps")} laps old</p>
      <div class="under"><p class="state">${left} laps to go. A normal pit stop here costs about ${Math.round(d.track.pit_loss_s)} s.</p>${share}
      <details class="more" data-d="set"${this.open.set ? " open" : ""}><summary>More about your car and the simulation</summary>${common}
        <label>Your pace against the cars around you${sel("pace", Array.from({ length: 21 }, (_, i) => (i - 10) / 20).map(v =>
          [v, v ? `${Math.abs(v).toFixed(2)} s a lap ${v < 0 ? "faster" : "slower"}` : "The same"]), a.pace, "Your pace")}</label>
        <label class="tick"><input type="checkbox" data-ask="two"${a.two ? " checked" : ""}>Already used two types of tyre</label></div></details>
      <details class="more" data-d="riv"${this.open.riv ? " open" : ""}><summary>Edit the other cars</summary>
        <p class="note">They start as a typical field on the same tyres as you. Pace is seconds per lap against you, and negative is faster.</p>
        <div class="rivals"><table><thead><tr><th>Car</th><th>Gap to leader (s)</th><th>Tyres</th><th>Tyre age</th><th>Pace</th><th>Used two types</th></tr></thead><tbody>${
          d.cars.map((c, i) => i === d.you ? "" : `<tr data-rival>${[["name", "text"], ["gap", "number"]].map(([k, t]) =>
            `<td><input type="${t}" step="any" data-k="${k}" value="${esc(c[k])}" aria-label="${k}"></td>`).join("")}<td><select data-k="compound" aria-label="tyres">${
            opts(Object.keys(LETTER).map(x => [x, x]), c.compound)}</select></td><td><input type="number" data-k="age" min="0" max="80" value="${c.age}" aria-label="tyre age"></td>
            <td><input type="number" step="0.05" data-k="pace" value="${c.pace}" aria-label="pace"></td><td><input type="checkbox" data-k="two"${c.two ? " checked" : ""} aria-label="used two types"></td></tr>`).join("")
        }</tbody></table></div><div class="acts" style="margin-top:12px"><button class="ghosted" data-rivals="use">Use these cars</button>${
          a.rivals ? `<button class="ghosted" data-rivals="reset">Back to a typical field</button>` : ""}</div></details></div>`;
    }
    this.$(".ask").innerHTML = s; this.slots = null;
    this.hugAll();
  }
  hugAll() { for (const el of this.root.querySelectorAll(".sentence select")) this.hug(el); }
  /** Make a select as wide as the chosen words, so that the sentence reads like one. */
  hug(el) {
    const probe = document.createElement("span");
    probe.style.cssText = "position:absolute;visibility:hidden;white-space:pre;font-weight:650";
    probe.textContent = el.selectedOptions[0]?.textContent ?? "";
    el.parentElement.append(probe);
    el.style.width = `calc(${Math.ceil(probe.getBoundingClientRect().width)}px + .35em)`;
    probe.remove();
  }

  verdict() {
    const { d } = this, p = d.plans[0], me = d.cars[d.you];
    if (!p) {
      this.$(".verdict").innerHTML = `<h2>No stop to plan here</h2><p>There aren't enough laps left for another set of tyres to count. Pick an earlier lap.${
        d.ask.mode === "own" && !d.ask.two ? " If you have already used two types of tyre, tick that in the settings above." : ""}</p><ol class="story"></ol>`;
      return;
    }
    const close = d.tooClose, set = [[0, me.compound], ...p.stops];
    this.$(".verdict").innerHTML = `
      <h2>${close ? "Too close to call" : headline(p.stops)}</h2>
      ${close ? `<p>${headline(p.stops)}, or ${headline(d.plans[1].stops).replace(/^./, c => c.toLowerCase())}. They finish in almost the same place on average.</p>` : ""}
      <div class="tyres">${set.map(([, c], i) => tyre(c, "spin", i)).join("")}</div>
      <dl class="odds">${[["Likely finish", range(p.low, p.high)], ["Win", pct(p.win)], ["Podium", pct(p.podium)], ["Points", pct(p.points)]]
        .map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>
      <ol class="story" aria-label="What has happened in this replay"></ol>`;
  }

  /* ---------- the replay ---------- */
  /** Turn gaps and lap lengths into the moment each car crosses the line. */
  run(rep, i) {
    const r = rep.runs[Math.min(i, rep.runs.length - 1)], n = rep.laps.length, clock = [0];
    for (const s of rep.laps) clock.push(clock.at(-1) + s);
    const cars = r.gaps.map((g, c) => ({
      c, gaps: g, t: g.map((v, k) => clock[k] + v), last: g.length - 1, out: r.out[c] && g.length <= n,
      stops: r.stops[c], pit: new Map(r.stops[c].map(s => [s[0] - this.d.lap, s])), at: 0,
    }));
    // Order at the end of every lap. Lapped cars that stop a lap early keep their place behind.
    const order = Array.from({ length: n + 1 }, (_, k) => cars.filter(x => !(x.out && x.last < k))
      .sort((a, b) => (Math.min(b.last, k) - Math.min(a.last, k)) || a.t[Math.min(a.last, k)] - b.t[Math.min(b.last, k)]).map(x => x.c));
    const place = order.map(o => { const p = []; o.forEach((c, j) => { p[c] = j + 1; }); return p; });
    const lead = order.map((o, k) => Math.min(...cars.filter(x => x.last >= k).map(x => x.t[k])));
    return { rep, r, n, clock, cars, order, place, lead, end: Math.max(...cars.map(x => x.t.at(-1))) + 4 };
  }
  load() {
    const { d } = this, rep = d.replays[this.sim];
    if (!rep) { this.now = null; this.$(".controls").innerHTML = this.$(".laps").innerHTML = this.$(".tower").innerHTML = ""; this.clear(); return; }
    this.real = rep.runs.length === 1 && d.ask.mode === "real" && this.sim === d.replays.length - 1;
    this.now = this.run(rep, this.plan);
    this.alt = !this.real && this.ghost >= 0 && this.ghost !== this.plan ? this.run(rep, this.ghost) : null;
    this.t = 0; this.told = -1;
    this.events = this.tell(); this.controls(); this.chart(); this.rows(); this.paint(true);
  }

  /** Say what happened to you, read off the lap-by-lap result. */
  tell() {
    const { now, d } = this, me = now.cars[d.you], who = d.ask.mode === "own" ? "You" : d.cars[d.you].name, you = who === "You", out = [];
    const verb = (a, b) => (you ? a : b), add = (k, text, t, lap = d.lap + k - 1) => out.push({ lap, text, t: t ?? now.lead[k] });
    add(0, d.next ? `${who} is ${ord(now.place[0][d.you])} after the first corners` : `${who} ${verb("start", "starts")} from here in ${ord(now.place[0][d.you])}`, 0);
    for (const [kind, a] of now.rep.slow) add(a - d.lap, kind === "sc" ? "Safety car. The field closes up" : "Virtual safety car. Everyone slows down", undefined, a);
    for (let k = 1; k <= now.n; k++) {
      const p = now.place[k][d.you], q = now.place[k - 1][d.you], stop = me.pit.get(k - 1);
      for (const x of now.cars) if (x.out && x.last === k - 1 && x !== me && now.place[k - 1][x.c] <= 6)
        add(k, `${d.cars[x.c].name} is out of the race from ${ord(now.place[k - 1][x.c])}`);
      if (me.out && me.last === k - 1) { add(k, `${who} ${verb("retire", "retires")} from the race`); break; }
      if (!p || k > me.last) continue;
      if (stop) add(k, `${who} ${verb("pit", "pits")} for ${stop[1]}s and ${verb("rejoin", "rejoins")} ${ord(p)}`, me.t[k]);
      else if (p !== q) {
        const ahead = new Set(now.order[k - 1].slice(0, q - 1));
        const passed = now.order[k].slice(p).filter(c => ahead.has(c)), ran = passed.filter(c => !now.cars[c].pit.has(k - 1));
        const names = list((ran.length ? ran : passed).slice(0, 2).map(c => d.cars[c].name));
        if (p < q) add(k, !passed.length ? `${who} ${verb("move", "moves")} up to ${ord(p)}` : ran.length
          ? `${who} ${verb("get", "gets")} ahead of ${names} for ${ord(p)}` : `${names} ${passed.length > 1 ? "pit" : "pits"}, and ${verb("you are", `${who} is`)} ${ord(p)}`, me.t[k]);
        else add(k, `${who} ${verb("drop", "drops")} to ${ord(p)}`, me.t[k]);
      }
    }
    const fin = now.r.finish[d.you];
    if (!me.out && fin) add(now.n, `${who} ${verb("finish", "finishes")} ${ord(fin)}`, me.t.at(-1) + .01);
    return out.sort((a, b) => a.t - b.t);
  }

  controls() {
    const { d } = this, plans = d.plans.map((p, i) => [i, planName(p.stops) + (p.yours ? " (yours)" : p.real ? " (what they did)" : "")]);
    this.$(".controls").innerHTML = `<button class="play" data-play></button>
      <label>Race<select data-view="sim">${opts(d.replays.map((r, i) => [i, r.title === "What really happened" ? r.title : `Simulated: ${r.title.toLowerCase()}`]), this.sim)}</select></label>
      ${this.real || !plans.length ? "" : `<label>Plan<select data-view="plan">${opts(plans, this.plan)}</select></label>
      <label>Ghost car<select data-view="ghost">${opts([[-1, "None"], ...plans.filter(([i]) => i !== this.plan)], this.ghost)}</select></label>`}
      <div class="seg" role="group" aria-label="Speed">${SPEEDS.map(([n, v]) => `<button data-speed="${v}" aria-pressed="${v === this.speed}">${n}</button>`).join("")}</div>`;
    this.playLabel();
  }
  playLabel() {
    const over = this.now && this.t >= this.now.end;
    for (const b of this.root.querySelectorAll("[data-play]")) b.innerHTML = this.playing ? `<svg viewBox="0 0 18 18"><path d="M3 1h4v16H3zM11 1h4v16h-4z"/></svg>Pause`
      : `<svg viewBox="0 0 18 18"><path d="M3 1l13 8-13 8z"/></svg>${over ? "Replay" : "Play"}`;
  }
  play() {
    if (!this.now) return;
    if (this.t >= this.now.end) { this.t = 0; }
    this.playing = true; this.playLabel();
    cancelAnimationFrame(this.raf);
    let last = performance.now();
    const step = ts => {
      if (!this.playing || !this.root.isConnected) return;
      const dt = Math.min(0.1, (ts - last) / 1000); last = ts;
      this.seek(this.t + dt * this.speed * this.d.track.lap_s);
      if (this.t >= this.now.end) this.pause(); else this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }
  pause() { this.playing = false; cancelAnimationFrame(this.raf); this.playLabel(); }
  seek(t) { this.t = clamp(t, 0, this.now.end); this.paint(); }
  /** Race time to the leader's laps done, and back. */
  lapAt(t) { const { lead, n } = this.now; if (t >= lead[n]) return n; let k = 0; while (k < n && lead[k + 1] <= t) k++; return k + clamp((t - lead[k]) / (lead[k + 1] - lead[k]), 0, 1); }
  timeAt(l) { const { lead, n } = this.now, k = Math.min(n - 1, Math.floor(l)); return lead[k] + (lead[k + 1] - lead[k]) * (l - k); }

  /** Where a car is: laps done since the start of the replay, and whether it is in the pit lane. */
  where(car, t) {
    const { t: T, last } = car;
    if (t < T[0]) return { p: (t - T[0]) / this.d.track.lap_s, lane: false };
    let k = car.at; if (T[k] > t) k = 0; while (k < last && T[k + 1] <= t) k++; car.at = k;
    const into = t - T[k];
    if (k === last) {                                                // finished, or about to retire
      const f = into / this.d.track.lap_s;
      return car.out ? { p: k + Math.min(f, 0.3), fade: clamp((f - 0.3) * 2, 0, 1) } : { p: k + f * 0.9, fade: clamp(f * 8, 0, 1), home: true };
    }
    const d = T[k + 1] - T[k], stop = car.pit.get(k);
    if (!stop) return { p: k + into / d, lane: car.pit.has(k - 1) && into / d < PIT_OUT };
    const cost = Math.min(stop[2], d * 0.6), run = (d - cost) * PIT_IN;
    return into < run ? { p: k + into / (d - cost) } : { p: k + PIT_IN + (1 - PIT_IN) * (into - run) / (d - run), lane: true };
  }
/** The opposite of where(): when a car reached this point of the race. */
  when(car, p) {
    const { t: T, last } = car, lap_s = this.d.track.lap_s;
    if (p < 0) return T[0] + p * lap_s;
    const k = Math.floor(p), f = p - k;
    if (k >= last) return T[last] + (p - last) * lap_s;
    const d = T[k + 1] - T[k], stop = car.pit.get(k);
    if (!stop) return T[k] + f * d;
    const cost = Math.min(stop[2], d * 0.6), run = (d - cost) * PIT_IN;
    return T[k] + (f < PIT_IN ? f * (d - cost) : run + (f - PIT_IN) / (1 - PIT_IN) * (d - run));
  }

  /* ---------- the circuit ---------- */
  fit() {
    const box = this.$(".map").getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1);
    this.w = box.width; this.h = box.height; this.canvas.width = this.w * dpr; this.canvas.height = this.h * dpr;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const pts = this.d.track.outline;
    this.path = null;
    this.$(".nomap").hidden = !!pts;
    if (!pts || !this.w) { this.ctx.clearRect(0, 0, this.w, this.h); return; }
    let best;                                                         // turn the circuit to fill the space
    const mx = 46, top = 74, bot = 44;
    for (let a = 0; a < 180; a += 6) {
      const c = Math.cos(a * Math.PI / 180), s = Math.sin(a * Math.PI / 180), q = pts.map(([x, y]) => [x * c - y * s, -(x * s + y * c)]);
      const xs = q.map(v => v[0]), ys = q.map(v => v[1]), x0 = Math.min(...xs), y0 = Math.min(...ys), W = Math.max(...xs) - x0, H = Math.max(...ys) - y0;
      const k = Math.min((this.w - 2 * mx) / W, (this.h - top - bot) / H);
      if (!best || k > best.k * 1.02) best = { k, q, x0, y0, W, H };
    }
    const ox = (this.w - best.W * best.k) / 2, oy = top + (this.h - top - bot - best.H * best.k) / 2;
    this.path = best.q.map(([x, y]) => [(x - best.x0) * best.k + ox, (y - best.y0) * best.k + oy]);
    const P = this.path, n = P.length;
    let area = 0; P.forEach((p, i) => { const q = P[(i + 1) % n]; area += p[0] * q[1] - q[0] * p[1]; });
    this.inside = area > 0 ? 1 : -1;
  }
  point(p, lane) {
    const P = this.path, n = P.length, f = ((p % 1) + 1) % 1 * n, i = Math.floor(f) % n, a = P[i], b = P[(i + 1) % n], u = f - Math.floor(f);
    let x = a[0] + (b[0] - a[0]) * u, y = a[1] + (b[1] - a[1]) * u;
    if (lane) {
      const q = ((p % 1) + 1) % 1, s = q > 0.5 ? (q - PIT_IN) / (1 - PIT_IN) : 1 - q / PIT_OUT, off = 15 * clamp(s * 3, 0, 1) * this.inside;
      const c = P[(i + 5) % n], e = P[(i - 4 + n) % n], dx = c[0] - e[0], dy = c[1] - e[1], l = Math.hypot(dx, dy) || 1;
      x += -dy / l * off; y += dx / l * off;
    }
    return [x, y];
  }
  clear() { this.ctx.clearRect(0, 0, this.w, this.h); }
  trace(from, to, lane, steps) { const g = this.ctx; g.beginPath(); for (let i = 0; i <= steps; i++) { const [x, y] = this.point(from + (to - from) * i / steps, lane); i ? g.lineTo(x, y) : g.moveTo(x, y); } }

  paint(force) {
    if (!this.now) return;
    const { now, d, ctx: g, t } = this, lap = this.lapAt(t), slow = now.rep.slow.find(([, a, b]) => lap + d.lap >= a && lap + d.lap < b + 1 && lap < now.n);
    const spots = now.cars.map(car => ({ car, ...this.where(car, t) })), mine = spots[d.you];
    if (this.path) {
      this.clear(); g.lineJoin = g.lineCap = "round";
      const loop = (w, c) => { this.trace(0, 0.99999, false, this.path.length * 2); g.closePath(); g.lineWidth = w; g.strokeStyle = c; g.stroke(); };
      loop(17, slow ? CAUTION : this.c.edge); loop(13, this.c.road);
      this.trace(PIT_IN, 1 + PIT_OUT, true, 80); g.lineWidth = 5; g.strokeStyle = this.c.pit; g.stroke();
      const [x0, y0] = this.point(0), [x1, y1] = this.point(0.004), a = Math.atan2(y1 - y0, x1 - x0);
      g.save(); g.translate(x0, y0); g.rotate(a); for (let i = 0; i < 8; i++) { g.fillStyle = i % 2 ? this.c.paper : this.c.deep; g.fillRect(i % 4 < 2 === i % 2 ? 0 : -3, -8 + Math.floor(i / 2) * 4, 3, 4); } g.restore();
      // your trail
      if (!mine.fade && !mine.lane) for (let i = 0; i < 14; i++) {
        this.trace(mine.p - (i + 1) * 0.006, mine.p - i * 0.006, false, 2); g.globalAlpha = 0.75 * (1 - i / 14); g.lineWidth = 7 * (1 - i / 18); g.strokeStyle = this.c.you; g.stroke();
      }
      g.globalAlpha = 1;
      const dot = (x, y, r, fill, ring) => { g.beginPath(); g.arc(x, y, r + 2, 0, 7); g.fillStyle = ring; g.fill(); g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = fill; g.fill(); };
      for (const s of [...spots].reverse()) {
        if (s === mine) continue;
        const [x, y] = this.point(s.p, s.lane); g.globalAlpha = 1 - (s.fade || 0); if (g.globalAlpha) dot(x, y, 5, COLOUR[this.fitted(s.car, s.p)], "#0b0b0f");
      }
      g.globalAlpha = 1;
      if (this.alt) {
        const a = this.where(this.alt.cars[d.you], t);
        if (!a.fade) { const [x, y] = this.point(a.p, a.lane); g.beginPath(); g.arc(x, y, 11, 0, 7); g.setLineDash([4, 4]); g.lineWidth = 2.5; g.strokeStyle = this.c.you; g.stroke(); g.setLineDash([]); }
      }
      if ((mine.fade || 0) < 1) {
        const [x, y] = this.point(mine.p, mine.lane); g.globalAlpha = 1 - (mine.fade || 0);
        dot(x, y, 8, COLOUR[this.fitted(mine.car, mine.p)], this.c.you); g.lineWidth = 4; g.strokeStyle = this.c.you; g.beginPath(); g.arc(x, y, 11, 0, 7); g.stroke();
        this.tag(x, y, d.cars[d.you].name, this.c.you, this.c.onyou); g.globalAlpha = 1;
      }
      if (slow && slow[0] === "sc") { const lead = Math.max(...spots.filter(s => !s.fade).map(s => s.p)), [x, y] = this.point(lead + 0.022); dot(x, y, 7, CAUTION, "#0b0b0f"); this.tag(x, y, "Safety car", CAUTION, "#241a00"); }
    }
    const shown = Math.min(d.laps, d.lap + Math.floor(lap));
    if (force || this.lastLap !== shown || this.lastSlow !== slow) {
      this.lastLap = shown; this.lastSlow = slow;
      this.$(".now").innerHTML = `<b>Lap ${shown}</b><span>of ${d.laps}, ${esc(d.track.name)}</span>`;
      const f = this.$(".flag"); f.hidden = !slow; f.textContent = slow?.[0] === "sc" ? "Safety car" : "Virtual safety car";
    }
    const x = this.px(lap); this.$(".clip")?.setAttribute("width", Math.max(0, x + 1)); this.$(".head")?.setAttribute("transform", `translate(${x},0)`);
    const slider = this.$("[data-scrub]"); if (slider && slider !== this.held) { slider.value = lap; slider.setAttribute("aria-valuetext", `Lap ${shown}`); }
    const tick = performance.now();
    if (force || tick - (this.stamp || 0) > 160 || !this.playing) { this.stamp = tick; this.standings(spots, lap); this.narrate(); }
  }
  tag(x, y, text, fill, ink) {
    const g = this.ctx; g.font = "700 14px Saira, sans-serif"; const w = g.measureText(text).width + 14, r = x + 18 + w > this.w ? x - 18 - w : x + 18;
    g.fillStyle = fill; g.beginPath(); g.roundRect(r, y - 12, w, 24, 4); g.fill(); g.fillStyle = ink; g.textBaseline = "middle"; g.fillText(text, r + 7, y + 1);
  }
  fitted(car, p) { let c = this.d.cars[car.c].compound; for (const [lap, n] of car.stops) if (lap - this.d.lap + 1 <= p) c = n; return c; }

  /* ---------- running order ---------- */
  rows() {
    const { d } = this, t = this.$(".tower");
    t.style.setProperty("--rows", d.cars.length);
    t.innerHTML = d.cars.map((c, i) => `<li class="${i === d.you ? "you" : ""}"><em></em><b>${esc(c.name)}</b><span></span><i></i></li>`).join("");
    this.li = [...t.children].map(el => ({ el, pos: el.children[0], gap: el.children[2], ty: el.children[3] }));
  }
  standings(spots, lap) {
    const { d, now } = this, key = s => (s.car.out && s.fade ? s.p - 1e4 : s.p);
    // A finished car keeps the place it crossed the line in.
    const end = lap >= now.n, rank = [...spots].sort((a, b) => (end && a.home && b.home ? now.place[now.n][a.car.c] - now.place[now.n][b.car.c] : 0) || (!!b.home - !!a.home) * end || key(b) - key(a));
    const leader = rank[0], at = rank.findIndex(s => s.car.c === d.you), phone = this.short && matchMedia("(max-width: 720px)").matches;
    const from = phone ? clamp(at - 3, 0, Math.max(0, rank.length - SHORT_ROWS)) : 0;
    this.$(".tower").classList.toggle("short", phone); this.$(".tower").style.setProperty("--rows", phone ? Math.min(SHORT_ROWS, rank.length) : rank.length);
    rank.forEach((s, i) => {
      const r = this.li[s.car.c], gone = s.car.out && s.fade > 0, set = (el, v) => { if (el.textContent !== v) el.textContent = v; };
      r.el.style.transform = `translateY(${(i - from) * 23.5}px)`; r.el.classList.toggle("gone", !!gone); r.el.classList.toggle("far", phone && (i < from || i >= from + SHORT_ROWS));
      set(r.pos, gone ? "" : String(i + 1));
      const behind = s.home ? s.car.gaps.at(-1) - leader.car.gaps[s.car.last] : this.t - this.when(leader.car, s.p);
      set(r.gap, gone ? "Out" : s.lane ? "In pit" : i ? `+${Math.max(0, behind).toFixed(1)}` : "Leader");
      const c = this.fitted(s.car, s.p); if (r.c !== c) { r.c = c; r.ty.innerHTML = tyre(c); }
    });
    const line = this.$(".ghostline");
    if (this.alt) {
      const a = this.where(this.alt.cars[d.you], this.t), m = spots[d.you], alt = this.alt.cars[d.you];
      const g = a.home && m.home ? alt.t.at(-1) - m.car.t.at(-1) : m.p >= a.p ? this.t - this.when(m.car, a.p) : this.when(alt, m.p) - this.t;
      const same = Math.abs(g) < 0.05, who = d.ask.mode === "own" ? "You are" : `${d.cars[d.you].name} is`;
      line.innerHTML = `<i></i>${(a.fade && alt.out) || (m.fade && m.car.out) ? "Ghost: same race, other plan" : same ? "Ghost is level: same race, other plan" : `${esc(who)} ${Math.abs(g).toFixed(1)} s ${g > 0 ? "ahead of" : "behind"} the ghost`}`;
    } else line.textContent = "";
  }
  narrate() {
    const n = this.events.filter(e => e.t <= this.t).length;
    if (n === this.told) return;
    this.told = n;
    const html = this.events.slice(Math.max(0, n - 4), n).reverse().map(e => `<li><button data-time="${e.t}"><span>Lap ${Math.max(1, e.lap)}</span><span>${esc(e.text)}</span></button></li>`).join("");
    for (const s of this.root.querySelectorAll(".story")) s.innerHTML = html;
  }

  /* ---------- lap chart, which is also the scrubber ---------- */
  px(l) { return this.cx0 + (this.cx1 - this.cx0) * l / (this.now?.n || 1); }
  chart() {
    const box = this.$(".laps");
    if (!this.now) return;
    const { d, now } = this, W = box.clientWidth || 800, H = W < 700 ? 220 : 250, top = 12, strip = H - 46, bot = strip - 14, n = d.cars.length;
    this.cx0 = 44; this.cx1 = W - 44;
    const y = p => top + (bot - top) * (p - 1) / Math.max(1, n - 1);
    const line = (run, c) => { const car = run.cars[c], pts = []; for (let k = 0; k <= run.n; k++) { const p = run.place[k][c]; if (!p) break; pts.push(`${this.px(k).toFixed(1)},${y(p).toFixed(1)}`); } return `M${pts.join("L")}`; };
    const me = now.cars[d.you], all = [], stints = [];
    let from = 0, c = d.cars[d.you].compound;
    for (const [lap, next] of me.stops) { stints.push([from, lap - d.lap + 1, c]); from = lap - d.lap + 1; c = next; }
    stints.push([from, me.out ? me.last : now.n, c]);
    now.cars.forEach(x => { if (x.c !== d.you) all.push(`<path d="${line(now, x.c)}"/>`); });
    const step = now.n > 45 ? 10 : 5, ticks = []; for (let l = Math.ceil(d.lap / step) * step; l <= d.laps; l += step) ticks.push(l);
    const last = now.place.findLast(p => p[d.you])?.[d.you];
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true">
      <defs><clipPath id="sofar"><rect class="clip" x="0" y="0" width="0" height="${H}"/></clipPath></defs>
      ${now.rep.slow.map(([k, a, b]) => `<rect x="${this.px(a - d.lap)}" y="0" width="${this.px(b - a + 1) - this.cx0}" height="${strip - 6}" fill="${CAUTION}" opacity="${k === "sc" ? 0.3 : 0.16}"/>`).join("")}
      <g fill="none" stroke="var(--edge)" stroke-width="1.5" stroke-linejoin="round" opacity=".45">${all.join("")}</g>
      <g fill="none" stroke="var(--quiet)" stroke-width="1.5" stroke-linejoin="round" opacity=".75" clip-path="url(#sofar)">${all.join("")}</g>
      ${this.alt ? `<path d="${line(this.alt, d.you)}" fill="none" stroke="var(--you)" stroke-width="2" stroke-dasharray="5 5" opacity=".8" clip-path="url(#sofar)"/>` : ""}
      <path d="${line(now, d.you)}" fill="none" stroke="var(--you)" stroke-width="2" opacity=".35"/>
      <g clip-path="url(#sofar)"><path d="${line(now, d.you)}" fill="none" stroke="var(--you)" stroke-width="4" stroke-linejoin="round"/></g>
      ${[1, 10, 20].filter(p => p <= n).map(p => `<text x="0" y="${y(p) + 4}">${ord(p)}</text>`).join("")}
      ${last ? `<text class="me" x="${W - 38}" y="${clamp(y(last) + 5, 14, bot)}">${me.out ? "Out" : ord(last)}</text>` : ""}
      ${stints.filter(s => s[1] > s[0]).map(([a, b, k]) => `<rect x="${this.px(a) + 1}" y="${strip}" width="${Math.max(2, this.px(b) - this.px(a) - 2)}" height="18" rx="3" fill="${COLOUR[k]}"/>${
        this.px(b) - this.px(a) > 22 ? `<text x="${(this.px(a) + this.px(b)) / 2}" y="${strip + 14}" text-anchor="middle" style="fill:var(--ontyre);font-weight:700">${LETTER[k]}</text>` : ""}`).join("")}
      ${ticks.map(l => `<text x="${this.px(l - d.lap + 1)}" y="${H - 8}" text-anchor="middle">${l === ticks[0] ? "Lap " : ""}${l}</text>`).join("")}
      <g class="head"><line y1="0" y2="${strip + 20}" stroke="var(--paper)" stroke-width="2"/></g></svg>
      <div style="padding-inline:${this.cx0 - 8}px"><input type="range" data-scrub min="0" max="${now.n}" step="0.05" value="0" aria-label="Lap in the replay"></div>
      <p class="note">Each line is a car's position, lap by lap. ${d.ask.mode === "own" ? "You are" : `${esc(d.cars[d.you].name)} is`} the thick line, and the bar below it shows the tyres. Drag anywhere to move through the race.</p>`;
    const svg = box.querySelector("svg"), to = e => { const r = svg.getBoundingClientRect(); this.seek(this.timeAt(clamp((e.clientX - r.left - this.cx0) / (this.cx1 - this.cx0), 0, 1) * now.n)); };
    svg.onpointerdown = e => { this.pause(); svg.setPointerCapture(e.pointerId); this.drag = true; to(e); };
    svg.onpointermove = e => { if (this.drag) to(e); };
    svg.onpointerup = svg.onpointercancel = () => { this.drag = false; this.playLabel(); };
    const slide = box.querySelector("input");
    slide.oninput = () => { this.held = slide; this.pause(); this.seek(this.timeAt(+slide.value)); };
    slide.onchange = () => { this.held = null; };
  }

  /* ---------- comparison ---------- */
  stints(stops) { const { d } = this, out = []; let from = d.lap, c = d.cars[d.you].compound; for (const [lap, n] of stops) { out.push([lap - from + 1, c, from]); from = lap + 1; c = n; } out.push([d.laps - from + 1, c, from]); return out; }
  forecast() {
    const { d } = this, box = this.$(".forecast"), coming = d.ask.mode === "next";
    if (!coming || !d.forecast.length) { box.innerHTML = ""; return; }
    const top = Math.max(...d.forecast.map(r => r.win), .01);
    box.innerHTML = `<div class="section"><h2>Who is likely to win</h2>
      <p class="note">From the same ${d.ask.sims.toLocaleString("en")} simulated races, with ${esc(d.cars[d.you].name)} on the best plan. ${
        d.next.gridFrom === "pace" ? "This is a rough guess until qualifying has been run." : ""} ${d.ask.race.startsWith("2027") && d.next.basis.includes("2026") ? "Cars change over the winter, and this forecast can't know how." : ""}</p>
      <div class="odds-table"><table><thead><tr><th>Driver</th><th>Win</th><th>Podium</th><th>Points</th><th>Likely finish</th></tr></thead><tbody>${
        d.forecast.map(r => `<tr class="${r.car === d.you ? "you" : ""}"><th scope="row">${esc(d.cars[r.car].name)}<small>${esc(d.cars[r.car].team)}</small></th><td><i style="--v:${(r.win / top * 100).toFixed(1)}"></i>${pct(r.win)}</td><td>${pct(r.podium)}</td><td>${pct(r.points)}</td><td>${range(r.low, r.high)}</td></tr>`).join("")
      }</tbody></table></div></div>`;
  }
  compare() {
    const { d } = this, box = this.$(".compare");
    if (!d.plans.length) { box.innerHTML = ""; return; }
    const top = Math.max(...d.plans.flatMap(p => p.spread)), n = d.cars.length, who = d.ask.mode === "own" ? "You" : d.cars[d.you].name;
    const fact = d.ask.mode !== "real" ? "" : d.finish
      ? ` In the real race, ${who} finished ${ord(d.finish)}${d.realStops.length ? ` with ${planName(d.realStops).replace(":", " from here,")}` : " without stopping again"}.` : ` In the real race, ${who} did not finish.`;
    box.innerHTML = `<div class="section"><h2>How the plans compare</h2>
      <p class="note">The columns show where the car finishes across ${d.ask.sims.toLocaleString("en")} simulated races. The bright ones are the likely finish, which covers 8 in 10 of the races it completes. A safety car can add a cheap stop to any plan.${esc(fact)}</p>
      <div class="plans fresh">${d.plans.map((p, i) => `<article class="plan"><div>
        <h3>${esc(planName(p.stops))}${i === 0 ? `<small>${d.tooClose ? "Joint best" : "Best"}</small>` : ""}${i === 1 && d.tooClose ? "<small>Joint best</small>" : ""}${p.yours ? "<small>Yours</small>" : ""}${p.real ? "<small>What they did</small>" : ""}</h3>
        <div class="stints">${this.stints(p.stops).map(([k, c, f], j) => `<i class="${c[0]}" style="--n:${k};--i:${j}" data-tip="${cap(c)}, laps ${f} to ${f + k - 1}">${k > 3 ? `${LETTER[c]} ${k}` : ""}</i>`).join("")}</div>
        <p><b>${range(p.low, p.high)}</b> likely. Win <b>${pct(p.win)}</b>, podium <b>${pct(p.podium)}</b>, points <b>${pct(p.points)}</b>, retires <b>${pct(p.retires)}</b>.${
          i && p.slower !== null ? ` ${Math.abs(p.slower).toFixed(1)} s ${p.slower < 0 ? "faster" : "slower"} than the best plan on average.` : ""}</p></div>
        <div class="spread" role="img" aria-label="Finishing positions: average ${p.average}, likely ${range(p.low, p.high)}">${p.spread.map((v, j) =>
          `<i class="${j + 1 >= p.low && j + 1 <= p.high ? "in" : ""}" style="--v:${(v / top * 100).toFixed(1)}" data-p="${j === 0 || (j + 1) % 5 === 0 ? j + 1 : ""}" data-tip="${ord(j + 1)}: ${pct(v)}"></i>`).join("")}</div>
        <button class="ghosted" data-watch="${i}">Watch it</button></article>`).join("")}</div></div>`;
    this.marked();
  }
  marked() { for (const b of this.root.querySelectorAll("[data-watch]")) { const on = +b.dataset.watch === this.plan && !this.real; b.setAttribute("aria-pressed", on); b.textContent = on ? "On screen" : "Watch it"; } }
  hover(e) {
    const el = e.target.closest?.("[data-tip]"), tip = this.$(".tip"); tip.hidden = !el;
    if (el) { const r = el.getBoundingClientRect(); tip.textContent = el.dataset.tip; tip.style.left = `${clamp(r.left + r.width / 2, 70, innerWidth - 70)}px`; tip.style.top = `${r.top}px`; }
  }

  /* ---------- your own plan ---------- */
  builder() {
    const { d } = this, box = this.$(".builder"), s = this.draft, left = d.laps - d.lap;
    if (left < 1) { box.innerHTML = ""; return; }
    const used = new Set([d.cars[d.you].compound, ...s.map(x => x[1])]), illegal = !d.cars[d.you].two && used.size < 2;
    const bad = d.problem && JSON.stringify(d.ask.plan) === JSON.stringify(s) ? d.problem : illegal ? "A dry race needs two different types of tyre. Change one of them." : "";
    box.innerHTML = `<h2>Build your own plan</h2><p class="note">Drag a handle to move a stop. Press a tyre to change it. Then see how your plan does in the same simulated races.</p>
      <div class="build" style="padding-top:34px"><div class="strip">${this.stints(s).map(([k, c, f], j) => `<button class="${c[0]}" style="--n:${k}" data-stint="${j}"${j ? "" : " disabled"} aria-label="${j ? `Tyres after stop ${j}: ${c}. Press to change` : `Tyres fitted now: ${c}`}">${k / left > .07 ? `${cap(c)}<small>${k} laps</small>` : LETTER[c]}</button>`).join("")}
        ${s.map(([lap], j) => `<div class="grip" role="slider" tabindex="0" data-grip="${j}" aria-label="Lap of stop ${j + 1}" aria-valuemin="${d.lap}" aria-valuemax="${d.laps - 1}" aria-valuenow="${lap}" style="left:${(lap - d.lap + 1) / (left + 1) * 100}%"><span>Lap ${lap}</span></div>`).join("")}</div>
      <div class="acts"><button class="play" data-draft="test"${illegal || !s.length ? " disabled style='opacity:.5'" : ""}>Simulate my plan</button>
        ${s.length < 3 && left >= 2 ? `<button class="ghosted" data-draft="add">Add a stop</button>` : ""}${s.length ? `<button class="ghosted" data-draft="cut">Remove last stop</button>` : ""}
        <span class="problem" role="status">${esc(bad)}</span></div></div>`;
    for (const g of box.querySelectorAll(".grip")) {
      const j = +g.dataset.grip, move = lap => {
        const lo = j ? s[j - 1][0] + 1 : d.lap, hi = j < s.length - 1 ? s[j + 1][0] - 1 : d.laps - 1, v = clamp(lap, lo, hi);
        if (v === s[j][0]) return; s[j][0] = v; const strip = box.querySelector(".strip"); // resize in place so the pointer keeps its grip
        this.stints(s).forEach(([k, c], i) => { const b = strip.querySelector(`[data-stint="${i}"]`); b.style.setProperty("--n", k); b.innerHTML = k / left > .07 ? `${cap(c)}<small>${k} laps</small>` : LETTER[c]; });
        g.style.left = `${(v - d.lap + 1) / (left + 1) * 100}%`; g.firstChild.textContent = `Lap ${v}`; g.setAttribute("aria-valuenow", v);
      };
      g.onpointerdown = e => { g.setPointerCapture(e.pointerId); this.grip = g; };
      g.onpointermove = e => { if (this.grip === g) { const r = g.parentElement.getBoundingClientRect(); move(Math.round((e.clientX - r.left) / r.width * (left + 1)) + d.lap - 1); } };
      g.onpointerup = g.onpointercancel = () => { this.grip = null; };
      g.onkeydown = e => { const by = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -5, PageUp: 5 }[e.key]; if (by) { e.preventDefault(); move(s[j][0] + by); } };
    }
  }

  accuracy() {
    const a = this.d.accuracy, top = Math.max(...a.rows.flatMap(r => [r.simulator, r.hold])) * 1.25;
    this.$(".accuracy").innerHTML = `<h2>How accurate is it?</h2>
      <p class="note">It was tested on ${a.races.length} races from 2026 that it had not seen. At four points in each race it predicted where every running car would finish. The comparison is the simplest guess: everyone finishes where they are now.</p>
      <div class="acc"><div><p class="key"><span><i class="sim"></i>Simulator</span><span><i></i>Simple guess</span><span class="note">Places off on average. Shorter is better.</span></p>
        ${a.rows.map(r => `<div class="pair"><strong>${esc(r.when)}</strong><div class="sim" style="--v:${r.simulator / top * 100}">${r.simulator.toFixed(2)}</div><div style="--v:${r.hold / top * 100}">${r.hold.toFixed(2)}</div></div>`).join("")}</div>
        <ul class="plain"><li>Cars finished inside the predicted 8 in 10 range ${list(a.rows.map(r => pct(r.range80)))} of the time at those four points. That should be close to 80%.</li>
        <li>Before a race, its forecasts were ${a.before[0].simulator.toFixed(1)} places off without a grid and ${a.before[1].simulator.toFixed(1)} with one. Lining cars up in that order and leaving them there was ${a.before[0].hold.toFixed(1)} off both times.</li>
        <li>Treat high win chances with care. In the ${a.favourites[0].races} test races, cars given more than a 50% chance had ${pct(a.favourites[0].said)} on average, and won ${pct(a.favourites[0].won)} of the time. Over all ${a.favourites[1].races} dry races checked, including ones it was tuned on, it was ${pct(a.favourites[1].said)} and ${pct(a.favourites[1].won)}.</li><li>The test checks finishing positions. It can't prove that a different plan would have worked better, because each race only happens once.</li>
        <li>Rain and penalties are not simulated, and wet races are left out.</li></ul></div>
      <details class="more"><summary>What the numbers are based on</summary><ul class="plain">
        <li>Every car's race is simulated lap by lap, with tyre wear, pit stops, traffic, overtaking, safety cars and retirements.</li>
        <li>Tyre wear, pit stop time and overtaking are fitted to the dry races of 2025 and 2026. Driver pace comes from earlier races and the laps so far.</li>
        <li>How sharply worn-out tyres drop off is an assumption.</li><li>Rivals follow their own fastest plan. They don't react to what you do.</li>
        <li>Any car, yours included, may make a stop that isn't in its plan when a safety car makes it cheap. How readily they do that is matched to real races.</li>
        <li>In the replay, positions, gaps, stops and safety cars at the end of each lap come from the simulated or real race. Movement between those points is filled in, and a lap behind the safety car is shown at an assumed slower speed.</li>
        <li>Races tested: ${esc(list(a.races))}.</li></ul></details>`;
  }

  /* ---------- input ---------- */
  click(e) {
    const b = e.target.closest?.("button"); if (!b || !this.d || (this.root.classList.contains("busy") && !b.dataset.colour)) return;
    const x = b.dataset, go = el => this.$(el).scrollIntoView({ behavior: this.calm.matches ? "auto" : "smooth", block: "start" });
    if ("play" in x) this.playing ? this.pause() : this.play();
    else if (x.mode) { if (x.mode !== this.d.ask.mode) this.ask({ mode: x.mode, plan: null, race: null, driver: null, compound: null }); }
    else if ("share" in x) this.share(b);
    else if (x.grid === "use") this.ask({ grid: [...this.root.querySelectorAll("[data-slot]")].map(el => el.value), start: null, plan: null });
    else if (x.grid === "reset") this.ask({ grid: null, start: null, plan: null });
    else if (x.colour) { this.paintIn(x.colour); try { localStorage.setItem("colour", x.colour); } catch { /* not remembered */ } }
    else if (x.go) go(`.${x.go}`);
    else if (x.time) { this.seek(+x.time); }
    else if (x.speed) { this.speed = +x.speed; for (const s of this.root.querySelectorAll("[data-speed]")) s.setAttribute("aria-pressed", s === b); }
    else if (x.watch) { this.plan = +x.watch; if (this.ghost === this.plan || this.ghost < 0) this.ghost = this.plan ? 0 : 1; if (this.ghost >= this.d.plans.length) this.ghost = -1; if (this.real) this.sim = 0; this.load(); this.marked(); go(".stage"); if (!this.calm.matches) this.play(); }
    else if ("tower" in x) { this.short = !this.short; b.textContent = this.short ? "Show all cars" : "Show cars near you"; this.paint(true); }
    else if (x.stint) { const s = this.draft[+x.stint - 1], all = Object.keys(LETTER); s[1] = all[(all.indexOf(s[1]) + 1) % 3]; this.builder(); this.$(`[data-stint="${x.stint}"]`).focus(); }
    else if (x.draft === "test") { this.ask({ plan: this.draft.map(s => [...s]) }); go(".stage"); }
    else if (x.draft === "cut") { this.draft.pop(); this.builder(); }
    else if (x.draft === "add") {                                     // split the longest stint
      const st = this.stints(this.draft), i = st.reduce((m, v, k) => (v[0] > st[m][0] ? k : m), 0), [k, c, f] = st[i];
      if (k > 1) this.draft.splice(i, 0, [f + Math.floor(k / 2) - 1, i ? c : c === "hard" ? "medium" : "hard"]); this.builder();
    } else if (x.rivals === "reset") this.ask({ rivals: null });
    else if (x.rivals === "use") this.ask({ rivals: [...this.root.querySelectorAll("[data-rival]")].map(tr => Object.fromEntries([...tr.querySelectorAll("[data-k]")].map(i => [i.dataset.k, i.type === "checkbox" ? i.checked : i.type === "number" ? +i.value : i.value]))) });
  }
  async share(b) {
    // Streamlit's hosting shows the app inside a page one level up, at the same address without "~/+/".
    const url = `${location.origin}${location.pathname.replace("/~/+/", "/")}?${this.d.link}`;
    try { await navigator.clipboard.writeText(url); b.textContent = "Link copied"; setTimeout(() => { b.textContent = "Copy link"; }, 2000); }
    catch {                                                           // copying is blocked, so show it instead
      const box = document.createElement("input"); box.value = url; box.readOnly = true; box.className = "share"; box.setAttribute("aria-label", "Link to this scenario");
      b.replaceWith(box); box.select();
    }
  }
  change(e) {
    const el = e.target, k = el.dataset?.ask, v = el.dataset?.view;
    if (el.dataset?.slot) {
      const slots = [...this.root.querySelectorAll("[data-slot]")], names = this.slots || this.d.cars.map(c => c.name), i = +el.dataset.slot, j = names.indexOf(el.value);
      [names[i], names[j]] = [names[j], names[i]]; this.slots = names; slots.forEach((s, n) => { s.value = names[n]; });
    } else if (v) {
      const was = this.playing; this.pause(); this[v] = +el.value;
      if (v === "plan" && this.ghost === this.plan) this.ghost = this.plan ? 0 : this.d.plans.length > 1 ? 1 : -1;
      this.load(); this.marked(); if (was || v !== "ghost" && !this.calm.matches) this.play(); this.$(`[data-view=${v}]`)?.focus();
    } else if (k) {
      const change = { [k]: el.type === "checkbox" ? el.checked : ["race", "driver", "track", "compound"].includes(k) ? el.value : +el.value };
      // What you said about the old situation doesn't carry over to a new one.
      if (["race", "driver", "done", "track", "lap", "start"].includes(k)) change.plan = null;
      if (k === "driver") change.start = null;
      if (k === "race") Object.assign(change, { done: null, start: null, grid: null });
      if (k === "track") Object.assign(change, { lap: 1, age: 0, rivals: null });
      if (k === "lap") Object.assign(change, { age: null, gap: null, rivals: null });
      if (k === "position") Object.assign(change, { gap: null, rivals: null });
      if (["compound", "two"].includes(k)) change.plan = null;
      this.ask(change);
    }
  }
}

export default function mount({ parentElement, data, setStateValue }) {
  const host = parentElement.querySelector("#strategy") || parentElement;
  const page = host.page ||= new Page(host);
  page.send = ask => setStateValue("ask", ask);
  if (data) page.show(data);
  return () => { if (!host.isConnected) { page.pause(); page.sizes.disconnect(); } };
}
