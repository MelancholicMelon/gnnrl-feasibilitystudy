"use strict";

const number = new Intl.NumberFormat("en", {maximumSignificantDigits: 6});
const smallNumber = new Intl.NumberFormat("en", {maximumSignificantDigits: 4});
const svgNamespace = "http://www.w3.org/2000/svg";

function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function button(text, className = "") {
  const node = element("button", className, text);
  node.type = "button";
  return node;
}

function tensorRow(encoded, shape, agent, row) {
  const [, rows, units] = shape;
  const offset = (agent * rows + row) * units * 4;
  const data = atob(encoded);
  const bytes = new Uint8Array(units * 4);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = data.charCodeAt(offset + i);
  }
  const view = new DataView(bytes.buffer);
  return Array.from({length: units}, (_, i) => view.getFloat32(i * 4, true));
}

function activationColor(value, stage) {
  if (value === 0) return "var(--activation-zero)";
  const bound = stage.min < 0 ? Math.max(-stage.min, stage.max) : stage.max;
  const strength = Math.min(Math.abs(value) / bound, 1) * 100;
  const hue = value > 0 ? "var(--activation-positive)" : "var(--activation-negative)";
  return `color-mix(in srgb, ${hue} ${strength}%, var(--activation-zero))`;
}

function nodePositions(topology) {
  const count = topology.nodes.length;
  if (topology.positions) return topology.positions;
  if (topology.kind === "assignment") {
    const half = count / 2;
    return topology.nodes.map((_, i) => [i < half ? 17 : 83, 12 + 76 * (i % half) / (half - 1)]);
  }
  if (topology.kind === "grid") {
    const [width, height] = topology.dimensions;
    return topology.nodes.map((_, i) => [
      9 + 82 * Math.floor(i / height) / Math.max(1, width - 1),
      10 + 80 * (i % height) / Math.max(1, height - 1),
    ]);
  }
  if (topology.kind === "classic" || topology.kind === "reacher") {
    return topology.nodes.map((_, i) => [14 + 72 * i / (count - 1), 44]);
  }
  return topology.nodes.map((_, i) => {
    if (i === 0) return [50, 49];
    const angle = 2 * Math.PI * (i - 1) / (count - 1) - Math.PI / 2;
    return [50 + 38 * Math.cos(angle), 49 + 36 * Math.sin(angle)];
  });
}

class ModelPanel {
  constructor(root, model, tile, variant) {
    this.model = model;
    this.tile = tile;
    this.stage = model.stages[0];
    this.node = 0;
    this.followAgentCell = true;
    this.unit = 0;
    this.otherRows = {};
    this.images = new Map();
    const conventional = variant === "baseline";
    const panel = element("article", `trace-model ${variant}`);
    const heading = element("div", "trace-model-heading");
    heading.append(element("p", "trace-variant", conventional ? "Conventional" : "Graph-based"),
      element("h2", "", model.network));
    this.frame = element("canvas", "trace-frame");
    this.frame.width = tile.width;
    this.frame.height = tile.height;
    this.frame.setAttribute("role", "img");
    this.frame.setAttribute("aria-label", "Recorded Pygame frame");
    this.action = element("p", "trace-action");
    this.reward = element("p", "trace-reward");
    const scene = element("figure", "trace-scene");
    const sceneCaption = element("figcaption");
    sceneCaption.append(this.action, this.reward);
    scene.append(this.frame, sceneCaption);
    const architecture = element("section", "trace-architecture");
    architecture.append(element("h3", "", "Network layers"));
    this.flow = element("div", "trace-flow");
    this.flow.setAttribute("role", "group");
    this.flow.setAttribute("aria-label", `${model.network} layers in processing order`);
    const outcome = element("div", "trace-outcome");
    this.stageButtons = new Map();
    for (const stage of model.stages) {
      const control = button(stage.label, "trace-stage");
      const [, rows, units] = stage.shape;
      control.append(element("small", "", rows === 1 ? `${units}` : `${rows} × ${units}`));
      control.addEventListener("click", () => {
        this.stage = stage;
        this.unit = 0;
        this.renderLayer();
      });
      if (stage.id === "decision" || stage.id === "critic") {
        outcome.append(control);
      } else {
        if (this.flow.childElementCount) this.flow.append(this.arrow());
        this.flow.append(control);
      }
      this.stageButtons.set(stage.id, control);
    }
    this.flow.append(this.arrow(), outcome);
    architecture.append(this.flow);

    const inspection = element("section", "trace-inspection");
    this.layerHeading = element("h3", "trace-layer-heading");
    this.detail = element("p", "trace-detail");
    this.rowSelect = element("select");
    this.rowSelect.addEventListener("change", () => this.selectRow(Number(this.rowSelect.value)));
    this.rowControl = element("label", "trace-row-control", "Inspect ");
    this.rowControl.append(this.rowSelect);
    this.tensor = element("div", "trace-tensor");
    this.tensor.addEventListener("pointerover", (event) => {
      const mark = event.target.closest("[data-unit]");
      if (mark) this.showValue(Number(mark.dataset.unit));
    });
    this.tensor.addEventListener("pointerleave", () => this.showValue(this.unit));
    this.tensor.addEventListener("click", (event) => {
      const mark = event.target.closest("[data-unit]");
      if (mark) this.selectUnit(Number(mark.dataset.unit));
    });
    this.unitInput = element("input");
    this.unitInput.type = "number";
    this.unitInput.min = 1;
    this.unitInput.addEventListener("input", () => {
      const index = this.unitInput.valueAsNumber - 1;
      if (index >= 0 && index < this.activations.length) this.selectUnit(index);
    });
    this.unitInput.addEventListener("blur", () => {
      this.unitInput.value = this.unit + 1;
    });
    const unitLabel = element("label", "", "Unit ");
    unitLabel.append(this.unitInput);
    this.value = element("output", "trace-value");
    this.value.setAttribute("aria-live", "off");
    this.valueBar = element("div", "trace-unit");
    this.valueBar.append(unitLabel, this.value);
    this.legend = element("div", "trace-legend");
    inspection.append(this.layerHeading, this.detail, this.rowControl, this.tensor, this.valueBar, this.legend);

    const source = element("details", "trace-checkpoint");
    source.append(element("summary", "", "Checkpoint SHA-256"), element("code", "", model.sha256));
    panel.append(heading, scene, architecture);
    if (model.topology) this.makeGraph(panel);
    panel.append(inspection, source);
    root.append(panel);
  }

  arrow() {
    const arrow = element("span", "trace-arrow", "→");
    arrow.setAttribute("aria-hidden", "true");
    return arrow;
  }

  makeGraph(panel) {
    const topology = this.model.topology;
    const graph = element("section", "trace-graph");
    const header = element("div", "trace-graph-heading");
    this.graphLabel = element("span", "");
    header.append(element("h3", "", "Graph connections"), this.graphLabel);
    const map = element("div", `trace-graph-map graph-${topology.kind}`);
    this.graphEdges = document.createElementNS(svgNamespace, "svg");
    this.graphEdges.setAttribute("viewBox", "0 0 100 100");
    this.graphEdges.setAttribute("preserveAspectRatio", "none");
    this.graphEdges.setAttribute("aria-hidden", "true");
    map.append(this.graphEdges);
    this.positions = nodePositions(topology);
    this.nodeButtons = topology.nodes.map((label, index) => {
      const point = button("", "trace-node");
      const plain = topology.kind === "classic" || topology.kind === "reacher";
      if (plain) point.append(element("span", "", label));
      if (topology.kind === "traffic" || topology.kind === "spread") {
        point.textContent = index === 0 ? (topology.kind === "traffic" ? "E" : "S") : index;
      }
      if (topology.kind === "routing") point.textContent = index + 1;
      if (topology.kind === "node_choice") point.textContent = index + 1;
      if (topology.kind === "assignment") {
        point.textContent = index < topology.nodes.length / 2 ? `W${index + 1}` : `J${index + 1 - topology.nodes.length / 2}`;
      }
      point.title = label;
      point.setAttribute("aria-label", label);
      point.style.left = `${this.positions[index][0]}%`;
      point.style.top = `${this.positions[index][1]}%`;
      point.addEventListener("click", () => {
        this.node = index;
        this.followAgentCell = false;
        if (topology.kind === "assignment") {
          const jobs = topology.nodes.length / 2;
          const stageId = index < jobs ? "messages" : "encoded";
          const firstJob = this.decision.available_actions[0];
          this.stage = this.model.stages.find((stage) => stage.id === stageId);
          this.otherRows[stageId] = index < jobs ? index * jobs + firstJob : index - jobs;
          this.unit = 0;
        } else if (!this.isNodeStage()) {
          this.stage = this.model.stages.find((stage) => stage.id === "embed");
          this.unit = 0;
        }
        this.renderLayer();
      });
      map.append(point);
      return point;
    });
    const descriptions = {
      classic: "Each node gets the measurements for one part of the simulator.",
      reacher: "The elbow links the shoulder to the target.",
      grid: "Each square talks to the squares directly above, below, left and right.",
      traffic: "Two cars share a link if they appear in the observation and their x/y distance is 0.6 or less in the network's input units.",
      spread: "Each node gets five messages, one from every other node.",
      routing: "Blue marks the current node. Gold marks the goal. Each round uses the three roads touching a node.",
      assignment: "Blue marks the current worker. Links connect workers still in line to jobs that are still open.",
      node_choice: "Blue outlines mark available choices. Rust marks past moves, gold marks task status, and a dashed outline marks the node shown below.",
    };
    graph.append(header, map, element("p", "trace-graph-caption", descriptions[topology.kind]));
    panel.append(graph);
  }

  drawGraph() {
    const topology = this.model.topology;
    if (!topology) return;
    const edges = this.decision?.edges ?? topology.edges ?? [];
    const visible = this.decision?.visible;
    const degree = edges.filter(([a, b]) => this.node === a || this.node === b).length;
    this.graphLabel.textContent = this.decision
      ? `${topology.nodes[this.node]} · ${degree} ${degree === 1 ? "link" : "links"}`
      : this.model.status;
    this.graphEdges.replaceChildren();
    this.nodeButtons.forEach((point, index) => {
      point.hidden = Boolean(visible && !visible.includes(index));
      point.disabled = !this.decision;
      point.classList.toggle("agent-cell", index === this.decision?.agent_cell);
      point.classList.toggle("current-node", index === this.decision?.current_node);
      point.classList.toggle("goal-node", index === this.decision?.goal);
      point.classList.toggle("available-node", Boolean(this.decision?.available_actions?.includes(index)));
      point.classList.toggle("picked-node", Boolean(this.decision?.selected_nodes?.includes(index)));
      point.classList.toggle("context-node", Boolean(this.decision?.context_nodes?.includes(index)));
      point.setAttribute("aria-pressed", String(Boolean(this.decision && index === this.node)));
    });
    if (!this.decision) return;
    for (const [from, to] of edges) {
      const line = document.createElementNS(svgNamespace, "line");
      line.setAttribute("x1", this.positions[from][0]);
      line.setAttribute("y1", this.positions[from][1]);
      line.setAttribute("x2", this.positions[to][0]);
      line.setAttribute("y2", this.positions[to][1]);
      if (from === this.node || to === this.node) line.classList.add("connected");
      if (topology.directed) {
        const [ax, ay] = this.positions[from];
        const [bx, by] = this.positions[to];
        const angle = Math.atan2(by - ay, bx - ax);
        const x = ax + .84 * (bx - ax);
        const y = ay + .84 * (by - ay);
        const arrow = document.createElementNS(svgNamespace, "polyline");
        const wing = offset => `${x - 3 * Math.cos(angle + offset)},${y - 3 * Math.sin(angle + offset)}`;
        arrow.setAttribute("points", `${wing(.55)} ${x},${y} ${wing(-.55)}`);
        this.graphEdges.append(arrow);
      }
      this.graphEdges.append(line);
    }
  }

  async imageFor(path) {
    if (!this.images.has(path)) {
      if (this.images.size >= 2) this.images.delete(this.images.keys().next().value);
      const image = new Image();
      image.src = path;
      this.images.set(path, image.decode().then(() => image));
    }
    return this.images.get(path);
  }

  async drawFrame(index) {
    const {width, height, columns, page_size: pageSize} = this.tile;
    const file = this.model.atlases[Math.floor(index / pageSize)];
    const tile = index % pageSize;
    try {
      const image = await this.imageFor(file);
      if (index !== this.frameIndex) return;
      this.frame.getContext("2d").drawImage(image, (tile % columns) * width,
        Math.floor(tile / columns) * height, width, height, 0, 0, width, height);
    } catch {
      if (index !== this.frameIndex) return;
      this.frame.getContext("2d").clearRect(0, 0, width, height);
      this.reward.textContent += " · Frame could not load";
    }
  }

  show(step, agent) {
    const length = this.model.steps.length;
    const index = step - 1;
    this.agent = agent;
    this.decision = this.model.steps[index];
    const visible = this.decision?.visible;
    if (visible && !visible.includes(this.node)) this.node = visible[0];
    if (this.followAgentCell && this.decision?.agent_cell !== undefined) {
      this.node = this.decision.agent_cell;
    }
    this.frameIndex = Math.min(index, length);
    this.drawFrame(this.frameIndex);
    if (this.decision) {
      const action = this.decision.action;
      if (this.model.continuous) {
        const applied = this.decision.applied_action[0];
        this.action.textContent = `Applied torque (${applied.map(smallNumber.format).join(", ")})`;
      } else {
        this.action.textContent = this.model.actions[Array.isArray(action) ? action[agent] : action];
        if (this.decision.exits) this.action.textContent += ` → Node ${this.decision.exits[action] + 1}`;
      }
      this.frame.setAttribute("aria-label", `Pygame frame before decision ${step}`);
      this.reward.textContent = `Reward ${smallNumber.format(this.decision.reward)} · Return ${smallNumber.format(this.decision.return)}`;
    } else {
      this.action.textContent = this.model.status;
      this.frame.setAttribute("aria-label", "Final Pygame frame");
      this.reward.textContent = `${length} decisions · Return ${smallNumber.format(this.model.return)}`;
    }
    this.renderLayer();
  }

  isNodeStage() {
    const nodes = this.model.topology?.nodes;
    return nodes && this.stage.rows.length === nodes.length
      && this.stage.rows.every((name, index) => name === nodes[index]);
  }

  selectRow(row) {
    if (this.isNodeStage()) {
      this.node = row;
      this.followAgentCell = false;
    }
    else this.otherRows[this.stage.id] = row;
    this.unit = 0;
    this.renderLayer();
  }

  renderLayer() {
    const stage = this.stage;
    this.stageButtons.forEach((control, id) => {
      control.disabled = !this.decision;
      control.setAttribute("aria-pressed", String(stage.id === id));
    });
    this.drawGraph();
    this.layerHeading.textContent = stage.label;
    this.detail.textContent = this.decision ? stage.detail : "This policy has taken its last action.";
    this.rowControl.hidden = !this.decision || stage.rows.length === 0;
    this.legend.hidden = !this.decision;
    this.valueBar.hidden = !this.decision;
    this.tensor.replaceChildren();
    if (!this.decision) return;

    const nodeStage = this.isNodeStage();
    const cell = stage.rows.length ? this.decision.agent_cell : undefined;
    const row = nodeStage ? this.node : (this.otherRows[stage.id] ?? cell ?? 0);
    this.rowSelect.replaceChildren(...stage.rows.map((name, i) => new Option(name, i)));
    this.rowSelect.value = row;
    this.activations = tensorRow(this.decision.values[stage.id], stage.shape, this.agent, row);
    this.unit = Math.min(this.unit, this.activations.length - 1);
    this.unitInput.max = this.activations.length;
    this.tensor.classList.toggle("trace-labeled", Boolean(stage.units.length));
    this.tensor.setAttribute("role", "group");
    this.tensor.setAttribute("aria-label", `${this.activations.length} values in this row`);
    this.activations.forEach((value, i) => {
      const choice = stage.id === "decision" && !this.model.continuous
        && i === (Array.isArray(this.decision.action) ? this.decision.action[this.agent] : this.decision.action);
      const mark = element("span", "trace-mark");
      mark.dataset.unit = i;
      mark.style.setProperty("--activation-color", activationColor(value, stage));
      if (stage.units.length) {
        mark.classList.add("trace-labeled-value");
        mark.append(element("span", "", stage.units[i] ?? `Unit ${i + 1}`),
          element("span", "trace-number", number.format(value)));
      }
      if (choice) {
        mark.classList.add("chosen");
        mark.firstChild.append(element("small", "chosen-label", "Selected"));
      }
      if (stage.id === "decision" && this.decision.available_actions &&
          !this.decision.available_actions.includes(i)) {
        mark.classList.add("unavailable");
        const reason = this.model.topology?.kind === "assignment" || this.model.actions[i]?.startsWith("Job ")
          ? "Assigned" : "Unavailable";
        mark.firstChild.append(element("small", "chosen-label", reason));
      }
      this.tensor.append(mark);
    });
    const bound = stage.min < 0 ? Math.max(-stage.min, stage.max) : stage.max;
    this.legend.replaceChildren(
      element("span", "", stage.min < 0 ? `−${smallNumber.format(bound)}` : "0"),
      element("span", stage.min < 0 ? "trace-gradient signed" : "trace-gradient"),
      element("span", "", smallNumber.format(bound)),
    );
    this.selectUnit(this.unit);
  }

  showValue(index) {
    const label = this.stage.units[index] ?? `Unit ${index + 1}`;
    this.value.textContent = `${label} = ${number.format(this.activations[index])}`;
  }

  selectUnit(index) {
    this.tensor.children[this.unit]?.classList.remove("inspected");
    this.tensor.children[index].classList.add("inspected");
    this.unit = index;
    this.unitInput.value = index + 1;
    this.showValue(index);
  }
}

function guidedPlayback(trace, panels, setStep, finalState) {
  const tour = document.getElementById("trace-tour");
  const play = document.getElementById("tour-play");
  const back = document.getElementById("tour-prev");
  const next = document.getElementById("tour-next");
  const count = document.getElementById("tour-count");
  const heading = document.getElementById("tour-heading");
  const copy = document.getElementById("tour-intro");
  const continueLink = document.getElementById("tour-continue");
  const finalCopy = panels.map(panel => smallNumber.format(panel.model.return)).join(" and ");
  const scenes = [
    {title: "The starting state", text: copy.textContent},
    {title: "How each network reads it", text: document.getElementById("tour-layer-copy").textContent,
      layers: [tour.dataset.left, tour.dataset.right]},
    {title: "The first decision", text: "The highlighted score is the move each trained policy chose from the shared start.",
      layers: ["decision", "decision"]},
    {title: "The rest of the episode", text: "Watch how the choices change what each policy sees next."},
  ];
  const last = scenes.length - 1;
  let current = 0;
  let frame = 1;
  let running = false;
  let timer;

  function stop() {
    clearTimeout(timer);
    running = false;
    play.textContent = current === last && frame === finalState ? "Replay lesson" : "Play lesson";
  }

  function finish() {
    frame = finalState;
    setStep(frame);
    copy.textContent = `The recorded episode returns are ${finalCopy}, in the order shown. The benchmark page compares the policies across training seeds.`;
    continueLink.hidden = false;
    stop();
  }

  function show(index) {
    current = index;
    frame = 1;
    const scene = scenes[index];
    trace.dataset.scene = index;
    heading.textContent = scene.title;
    copy.textContent = scene.text;
    continueLink.hidden = true;
    count.value = `${index + 1} / ${scenes.length}`;
    back.disabled = index === 0;
    next.disabled = index === last;
    setStep(frame);
    if (scene.layers) {
      panels.forEach((panel, i) => panel.stageButtons.get(scene.layers[i]).click());
    }
  }

  function advance() {
    if (current < last) {
      timer = setTimeout(() => {
        show(current + 1);
        advance();
      }, 6900);
      return;
    }
    timer = setTimeout(() => {
      if (frame + 1 === finalState) {
        finish();
        return;
      }
      setStep(++frame);
      advance();
    }, Math.min(850, 6200 / finalState));
  }

  play.addEventListener("click", () => {
    if (running) {
      stop();
      return;
    }
    if (current === last && frame === finalState) show(0);
    running = true;
    play.textContent = "Pause";
    advance();
  });
  back.addEventListener("click", () => {
    stop();
    show(current - 1);
    stop();
  });
  next.addEventListener("click", () => {
    stop();
    show(current + 1);
    if (current === last) finish();
  });
  show(0);
}

async function showTrace() {
  const trace = document.getElementById("trace");
  const status = document.getElementById("trace-status");
  try {
    const response = await fetch("network.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (data.version !== 1) throw new Error("Unsupported trace version");
    trace.dataset.benchmark = data.benchmark;
    trace.dataset.graphKind = data.models.gnn.topology?.kind ?? "";
    const comparison = document.getElementById("trace-comparison");
    const panels = Object.entries(data.models).map(([variant, model]) =>
      new ModelPanel(comparison, model, data.tile, variant));
    const longest = Math.max(...panels.map((panel) => panel.model.steps.length));
    const slider = document.getElementById("trace-step");
    const count = document.getElementById("trace-count");
    const previous = document.getElementById("trace-prev");
    const next = document.getElementById("trace-next");
    const play = document.getElementById("trace-play");
    const agent = document.getElementById("trace-agent");
    const agents = data.models.baseline.agents;
    if (agents.length) {
      agent.replaceChildren(...agents.map((name, i) => new Option(name, i)));
      document.getElementById("trace-agent-control").hidden = false;
    }
    const layout = data.layout === "shifted" ? "Shifted layout · " : "";
    document.getElementById("trace-source").textContent =
      `${layout}Environment seed ${data.env_seed} · Training seed ${data.train_seed} · ${data.weights}`;
    const finalState = longest + 1;
    slider.max = finalState;
    let step = 1;
    let timer = null;

    function pause() {
      clearInterval(timer);
      timer = null;
      play.textContent = "Play";
    }

    function setStep(value) {
      step = value;
      slider.value = step;
      count.value = step === finalState ? "Final state" : `Decision ${step} of ${longest}`;
      slider.setAttribute("aria-valuetext", count.value);
      previous.disabled = step === 1;
      next.disabled = step === finalState;
      for (const panel of panels) panel.show(step, Number(agent.value));
    }

    previous.addEventListener("click", () => { pause(); setStep(step - 1); });
    next.addEventListener("click", () => { pause(); setStep(step + 1); });
    slider.addEventListener("input", () => { pause(); setStep(slider.valueAsNumber); });
    agent.addEventListener("change", () => { pause(); setStep(step); });
    play.addEventListener("click", () => {
      if (timer !== null) {
        pause();
        return;
      }
      if (step === finalState) setStep(1);
      play.textContent = "Pause";
      timer = setInterval(() => {
        setStep(step + 1);
        if (step === finalState) pause();
      }, 280);
    });
    if (trace.hasAttribute("data-guided")) guidedPlayback(trace, panels, setStep, finalState);
    else setStep(1);
    trace.hidden = false;
    status.hidden = true;
  } catch (error) {
    status.textContent = "Couldn't load the episode. If you opened the HTML file directly, try the local server command in the README.";
    console.error(error);
  }
}

showTrace();
