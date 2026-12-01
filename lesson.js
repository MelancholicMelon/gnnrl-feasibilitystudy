"use strict";

const palette = {
  background: "#142134", ink: "#f7f0df", muted: "#bcc9da", edge: "#526179", node: "#263952",
  baseline: "#83c6ef", gnn: "#f2a582", gold: "#f5d47f", dim: "#344862",
};
const variants = ["baseline", "gnn"];
const labels = {baseline: "Conventional · MLP", gnn: "Graph network"};
const format = new Intl.NumberFormat("en", {minimumFractionDigits: 2, maximumFractionDigits: 2});

function label(ctx, text, x, y, size = 20, color = palette.ink, align = "left", weight = 500) {
  ctx.font = `${weight} ${size}px system-ui, sans-serif`;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillStyle = color;
  ctx.fillText(text, x, y);
}

function line(ctx, a, b, color, width = 1) {
  ctx.beginPath();
  ctx.moveTo(...a);
  ctx.lineTo(...b);
  ctx.lineWidth = width;
  ctx.strokeStyle = color;
  ctx.stroke();
}

function circle(ctx, point, radius, fill, border) {
  ctx.beginPath();
  ctx.arc(...point, radius, 0, 2 * Math.PI);
  ctx.fillStyle = fill;
  ctx.fill();
  if (border) {
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = border;
    ctx.stroke();
  }
}

function rect(ctx, x, y, width, height, color) {
  ctx.fillStyle = color;
  ctx.fillRect(x, y, width, height);
}

function fade(value, start, end) {
  return Math.max(0, Math.min(1, (value - start) / (end - start)));
}

function panels(view) {
  if (view.narrow) {
    return [0, 1].map(i => ({x: 23, y: 16 + i * 236, w: 384, h: 218}));
  }
  return [0, 1].map(i => ({x: 36 + i * 516, y: 26, w: 472, h: 353}));
}

function heading(ctx, box, text, color) {
  label(ctx, text, box.x + 4, box.y + 15, 21, color, "left", 700);
}

function map(ctx, data, box, options = {}) {
  const {trail = [], round, distance, ports, focus = data.start,
    color = palette.baseline, motion = 0, next} = options;
  const points = data.positions.map(([x, y]) => [
    box.x + x * box.w / 100, box.y + (y - 10) * box.h / 70,
  ]);
  const radius = Math.min(18, box.w / 24, box.h / 7.8);
  for (const [a, b] of data.edges) {
    const active = round !== undefined && Math.max(distance[a], distance[b]) <= round &&
      distance[a] !== distance[b];
    line(ctx, points[a], points[b], active ? palette.gnn : palette.edge, active ? 3 : 1.4);
  }
  for (let i = 1; i < trail.length; i++) {
    line(ctx, points[trail[i - 1]], points[trail[i]], color, 4);
  }
  for (const [id, point] of points.entries()) {
    const reached = round !== undefined && distance[id] <= round;
    if (reached && distance[id] === round) {
      ctx.globalAlpha = .25 + .2 * (1 - motion);
      circle(ctx, point, radius + 7 + motion * 4, palette.gnn);
      ctx.globalAlpha = 1;
    }
    const fill = id === data.goal ? palette.gold : id === focus ? color : reached ? "#815643" : palette.node;
    circle(ctx, point, radius, fill, id === focus ? color : palette.edge);
    label(ctx, String(id + 1), point[0], point[1], Math.max(15, radius * .95),
      id === focus || id === data.goal ? palette.background : palette.ink, "center", 700);
    if (ports && data.exits.includes(id)) {
      const port = data.exits.indexOf(id) + 1;
      const marker = [point[0] + radius * .9, point[1] - radius * .88];
      circle(ctx, marker, 8, palette.gnn, palette.background);
      label(ctx, String(port), ...marker, 10, palette.background, "center", 700);
    }
  }
  if (next !== undefined && motion > 0) {
    const a = points[focus];
    const b = points[next];
    const moving = [a[0] + (b[0] - a[0]) * motion, a[1] + (b[1] - a[1]) * motion];
    line(ctx, a, moving, color, 4);
    circle(ctx, moving, 5, color);
  }
}

function graphDistances({goal, edges, positions}) {
  const neighbors = positions.map(() => []);
  for (const [a, b] of edges) {
    neighbors[a].push(b);
    neighbors[b].push(a);
  }
  const distances = positions.map(() => Infinity);
  distances[goal] = 0;
  const queue = [goal];
  for (const node of queue) {
    for (const neighbor of neighbors[node]) {
      if (distances[neighbor] !== Infinity) continue;
      distances[neighbor] = distances[node] + 1;
      queue.push(neighbor);
    }
  }
  return distances;
}

function drawInput(ctx, view, routing, t) {
  const [dense, graph] = panels(view);
  heading(ctx, dense, "Flatten the observation", palette.baseline);
  heading(ctx, graph, "Keep the roads as links", palette.gnn);
  const matrix = routing.positions.map((_, node) => [
    node === routing.start, node === routing.goal, ...routing.exits.map(exit => node === exit),
    ...routing.positions.map((_, other) => routing.edges.some(
      ([a, b]) => (a === node && b === other) || (a === other && b === node))),
  ]);
  const cell = view.narrow ? 10 : 15;
  const center = dense.x + dense.w / 2;
  const left = center - 7.5 * cell;
  const top = dense.y + 50;
  matrix.forEach((values, row) => values.forEach((value, col) => {
    const fill = value ? (col < 5 ? palette.gold : palette.baseline) : palette.dim;
    rect(ctx, left + col * cell, top + row * cell, cell - 2, cell - 2, fill);
  }));
  const ribbon = matrix.flat();
  const bit = (dense.w - 28) / ribbon.length;
  const ribbonY = top + 10 * cell + (view.narrow ? 16 : 40);
  ctx.globalAlpha = fade(t, .15, .6);
  line(ctx, [center, top + 10 * cell + 1], [center, ribbonY - 5], palette.muted, 1.4);
  ribbon.forEach((value, i) => rect(ctx, dense.x + 14 + i * bit, ribbonY, bit - .4, 10,
    value ? (i % matrix[0].length < 5 ? palette.gold : palette.baseline) : palette.dim));
  label(ctx, `${ribbon.length} numbers in one vector`, center, ribbonY + 28, 17, palette.muted, "center");
  ctx.globalAlpha = 1;
  const travel = fade(t, .22, .73);
  if (travel > 0 && travel < 1) {
    ribbon.forEach((value, i) => {
      if (!value) return;
      const col = i % matrix[0].length;
      const from = [left + (col + .5) * cell, top + (Math.floor(i / matrix[0].length) + .5) * cell];
      const to = [dense.x + 14 + (i + .5) * bit, ribbonY + 5];
      circle(ctx, from.map((start, axis) => start + (to[axis] - start) * travel), 2.6,
        col < 5 ? palette.gold : palette.baseline);
    });
  }
  map(ctx, routing, {x: graph.x, y: graph.y + 40, w: graph.w, h: graph.h - 43}, {ports: true});
}

function drawWave(ctx, view, data, t, distances) {
  const position = Math.min(t * 4, 3.999);
  const round = Math.floor(position);
  const width = view.narrow ? 414 : 758;
  const box = {x: (view.w - width) / 2, y: view.narrow ? 122 : 77, w: width, h: view.narrow ? 268 : 267};
  label(ctx, round ? `Round ${round}` : "Start at the goal", view.w / 2, view.narrow ? 67 : 37, 25,
    palette.gnn, "center", 700);
  map(ctx, data, box, {round, distance: distances, motion: position - round});
  label(ctx, "One road per round", view.w / 2, view.narrow ? 435 : 373, 19, palette.muted, "center");
}

function drawFeatures(ctx, view, data, t) {
  const count = data.features[0].length;
  const left = view.narrow ? 24 : 258;
  const stride = (view.w - 2 * left) / count;
  const first = view.narrow ? 127 : 92;
  const step = view.narrow ? 75 : 66;
  const bound = Math.max(...data.features.flat().map(Math.abs)) || 1;
  label(ctx, `The ${count} features at node ${data.follow + 1}`, view.w / 2, 43, 24,
    palette.ink, "center", 700);
  data.features.forEach((values, i) => {
    const y = first + i * step;
    ctx.globalAlpha = Math.max(.17, fade(t, (i - 1) * .2, i * .2 + .18));
    label(ctx, i === 0 ? "Before messages" : `After round ${i}`, left, y - 17, 17, palette.muted);
    values.forEach((value, j) => {
      rect(ctx, left + j * stride, y, stride - 2, 22, palette.dim);
      ctx.save();
      ctx.globalAlpha *= Math.abs(value) / bound;
      rect(ctx, left + j * stride, y, stride - 2, 22, value < 0 ? palette.baseline : palette.gnn);
      ctx.restore();
    });
    ctx.globalAlpha = 1;
  });
  label(ctx, "Brighter means a larger activation", view.w / 2, view.h - 36, 17, palette.muted, "center");
}

function drawScores(ctx, view, routing, t) {
  const largest = Math.max(...Object.values(routing.paths).flatMap(path => path.scores.map(Math.abs))) || 1;
  panels(view).forEach((box, i) => {
    const variant = variants[i];
    const {scores, chosen} = routing.paths[variant];
    const zero = box.x + box.w * .59;
    const length = box.w * .25;
    const lineHeight = view.narrow ? 43 : 65;
    const top = box.y + 62;
    heading(ctx, box, labels[variant], palette[variant]);
    line(ctx, [zero, top - 12], [zero, top + 2 * lineHeight + 17], palette.edge);
    scores.forEach((score, j) => {
      const y = top + j * lineHeight;
      const width = Math.abs(score / largest) * length * fade(t, .04 + j * .08, .55 + j * .08);
      const winner = j === chosen;
      const x = score < 0 ? zero - width : zero;
      rect(ctx, x, y - 7, width, 14, winner ? palette[variant] : palette.dim);
      label(ctx, `Exit ${j + 1} → ${routing.exits[j] + 1}`, box.x + 4, y, 17,
        winner ? palette[variant] : palette.muted, "left", winner ? 700 : 500);
      label(ctx, score.toFixed(3), box.x + box.w - 2, y, 17, palette.ink, "right");
    });
    label(ctx, `Chooses exit ${chosen + 1}`, box.x + 4, top + 3 * lineHeight, 18,
      palette[variant], "left", 700);
  });
}

function drawRoutes(ctx, view, routing, t) {
  const end = Math.max(...variants.map(variant => routing.paths[variant].nodes.length - 1));
  const replay = Math.min(end, fade(t, .03, .89) * end);
  panels(view).forEach((box, i) => {
    const variant = variants[i];
    const {nodes, arrived} = routing.paths[variant];
    const step = Math.min(Math.floor(replay), nodes.length - 1);
    const done = step === nodes.length - 1;
    heading(ctx, box, labels[variant], palette[variant]);
    map(ctx, routing, {x: box.x, y: box.y + 41, w: box.w, h: box.h - 78}, {
      trail: nodes.slice(0, step + 1), focus: nodes[step], color: palette[variant],
      motion: replay % 1, next: nodes[step + 1],
    });
    const text = done ? `${arrived ? "Goal reached" : "Time limit"} · ${step} moves` : `Move ${step}`;
    label(ctx, text, box.x + box.w / 2, box.y + box.h - 9, 18, palette[variant], "center", 700);
  });
}

function drawResults(ctx, view, title, rows, max, t, detail = "") {
  const middle = view.w / 2;
  const width = Math.min(670, view.w - 46);
  const left = middle - width / 2;
  const top = view.narrow ? 138 : 108;
  const step = rows.length === 4 ? 69 : 78;
  label(ctx, title, middle, view.narrow ? 73 : 40, 24, palette.ink, "center", 700);
  rows.forEach((row, index) => {
    const y = top + index * step;
    label(ctx, row.label, left, y, 17, palette.ink);
    label(ctx, row.value, left + width, y, 18, row.color, "right", 700);
    rect(ctx, left, y + 16, width - 4, 9, palette.dim);
    rect(ctx, left, y + 16, (width - 4) * row.score / max * fade(t, index * .1, .75 + index * .06),
      9, row.color);
  });
  if (detail) label(ctx, detail, middle, view.h - 31, 16, palette.muted, "center");
}

function board(ctx, jobs, box, {picks = [], highlights = [], color = palette.gnn} = {}) {
  const columns = jobs.payoffs.length;
  const w = Math.min(box.w / (columns + 1), 72);
  const h = Math.min(box.h / (columns + 1), 36);
  const start = box.x + (box.w - w * (columns + 1)) / 2;
  const center = (col, row) => [start + w * (col + 1.5), box.y + h * (row + 1.5)];
  for (let col = 0; col < columns; col++) {
    label(ctx, `J${col + 1}`, ...center(col, -1), 16, palette.muted, "center");
  }
  jobs.payoffs.forEach((payoffs, worker) => {
    label(ctx, `W${worker + 1}`, start + w * .5, box.y + h * (worker + 1.5), 16, palette.muted, "center");
    payoffs.forEach((payoff, job) => {
      const [x, y] = center(job, worker);
      const selected = picks[worker] === job;
      const claimed = picks.indexOf(job) >= 0 && picks.indexOf(job) < worker;
      const highlight = highlights.some(([r, c]) => r === worker && c === job);
      ctx.fillStyle = selected ? color : highlight ? palette.gold : claimed ? palette.background : palette.node;
      ctx.fillRect(x - w / 2 + 1, y - h / 2 + 1, w - 2, h - 2);
      label(ctx, claimed ? "·" : format.format(payoff), x, y, Math.max(12, Math.min(17, h - 5)),
        selected || highlight ? palette.background : claimed ? palette.edge : palette.ink, "center");
    });
  });
}

function drawJobsStart(ctx, view, jobs, t) {
  const job = jobs.policies.gnn.jobs[0];
  const other = jobs.payoffs.slice(1).reduce((best, row, i) =>
    row[job] > jobs.payoffs[best][job] ? i + 1 : best, 1);
  const width = Math.min(534, view.w - 44);
  label(ctx, "One job per worker", view.w / 2, 44, 25, palette.ink, "center", 700);
  const highlights = t > .25 ? [[0, job], [other, job]] : [[0, job]];
  board(ctx, jobs, {x: (view.w - width) / 2, y: view.narrow ? 105 : 80, w: width, h: 256}, {highlights});
  label(ctx, `J${job + 1} pays W1 ${format.format(jobs.payoffs[0][job])} and W${other + 1} ${format.format(jobs.payoffs[other][job])}`,
    view.w / 2, view.h - 36, 20, palette.gold, "center", 650);
}

function drawJobRollouts(ctx, view, jobs, t) {
  const count = jobs.payoffs.length;
  const step = Math.min(count, Math.floor(fade(t, .08, .87) * count));
  panels(view).forEach((box, i) => {
    const variant = variants[i];
    const picks = jobs.policies[variant].jobs.slice(0, step);
    const total = picks.reduce((sum, job, worker) => sum + jobs.payoffs[worker][job], 0);
    heading(ctx, box, labels[variant], palette[variant]);
    board(ctx, jobs, {x: box.x, y: box.y + 35, w: box.w, h: box.h - 64}, {picks, color: palette[variant]});
    label(ctx, `${step === count ? "Final payoff" : "Payoff so far"}  ${format.format(total)}`,
      box.x + box.w / 2, box.y + box.h - 10, 18, palette[variant], "center", 700);
  });
}

function lesson(routing, jobs) {
  const dist = graphDistances(routing);
  const route = "benchmarks/graph_routing/index.html";
  const assign = "benchmarks/job_assignment/index.html";
  const baseline = routing.paths.baseline;
  const graph = routing.paths.gnn;
  const moving = path => path.arrived ? "reaches the goal" : "runs out of moves";
  const routingRates = variants.map(variant => `${Math.round(routing.paths[variant].optimal_rate * 100)}%`);
  const [denseJobs, graphJobs] = variants.map(variant => jobs.policies[variant]);
  const displays = [
    [8, "Same map, same goal",
      `Both agents start at node ${routing.start + 1} and try to reach node ${routing.goal + 1}. The small numbers mark their three possible exits.`,
      (ctx, view, t) => {
        const width = view.narrow ? 410 : 764;
        label(ctx, `Start ${routing.start + 1}  →  Goal ${routing.goal + 1}`, view.w / 2, view.narrow ? 70 : 39,
          28, palette.ink, "center", 700);
        map(ctx, routing, {x: (view.w - width) / 2, y: view.narrow ? 113 : 82, w: width, h: 274},
          {ports: t > .16});
        label(ctx, "One of these roads crosses the bridge", view.w / 2, view.h - 38, 18,
          palette.muted, "center");
      }],
    [10, "One observation, two ways to read it",
      "The MLP reads one long list of numbers. The graph network keeps a separate set of features at each node. Roads tell it which nodes can exchange features.",
      (ctx, view, t) => drawInput(ctx, view, routing, t)],
    [13, "How far can a message travel?",
      "In one round a node can read its neighbors. In the next round it can hear from two roads away. The wave shows which nodes could have received information from the goal.",
      (ctx, view, t) => drawWave(ctx, view, routing, t, dist)],
    [10, "Look at the trained network's numbers",
      `Follow node ${routing.follow + 1}, the destination of exit ${routing.paths.gnn.chosen + 1}. These are its recorded features after each message round, drawn on the same scale.`,
      (ctx, view, t) => drawFeatures(ctx, view, routing, t)],
    [10, "Each network scores the three exits",
      `Each agent takes its highest estimate of future reward. The MLP picks exit ${baseline.chosen + 1} and the graph network picks exit ${graph.chosen + 1}.`,
      (ctx, view, t) => drawScores(ctx, view, routing, t)],
    [12, "Now follow the turns they took",
      `In the recorded replay, the MLP ${moving(baseline)} after ${baseline.nodes.length - 1} moves. The graph policy ${moving(graph)} after ${graph.nodes.length - 1} moves.`,
      (ctx, view, t) => drawRoutes(ctx, view, routing, t)],
    [9, "What happened on the other bridge maps?",
      `Five saved policies of each kind tried the same 50 bridge maps. The MLP found a shortest route in ${routingRates[0]} of episodes and the graph network in ${routingRates[1]}.`,
      (ctx, view, t) => {
        const rows = variants.map(variant => {
          const score = routing.paths[variant].optimal_rate;
          return {label: labels[variant], score, value: `${Math.round(score * 100)}%`, color: palette[variant]};
        });
        const score = routing.rule_optimal_rate;
        rows.push({label: "Prefer unvisited exits", score, value: `${Math.round(score * 100)}%`, color: palette.muted});
        drawResults(ctx, view, "Shortest routes on bridge maps", rows, 1, t);
      }],
    [10, "Change the problem. Allocate six jobs.",
      "There is one job per worker. The numbers tell us how much each worker would earn at each job. A job used now is gone for everyone still in line.",
      (ctx, view, t) => drawJobsStart(ctx, view, jobs, t), assign],
    [12, "A choice changes the rest of the board",
      `Watch each picked job disappear from the rows below. The MLP earns ${format.format(denseJobs.return)} in this run, and the graph network earns ${format.format(graphJobs.return)}.`,
      (ctx, view, t) => drawJobRollouts(ctx, view, jobs, t), assign],
    [10, "How close did they get to the best assignment?",
      `Across shifted boards, the MLP averages ${format.format(denseJobs.shifted_return)} and the graph network ${format.format(graphJobs.shifted_return)}. The best possible assignment averages ${format.format(jobs.exact_return)}.`,
      (ctx, view, t) => {
        const rows = variants.map(variant => ({label: labels[variant], score: jobs.policies[variant].shifted_return,
          value: format.format(jobs.policies[variant].shifted_return), color: palette[variant]}));
        rows.push({label: "Greedy assignment", score: jobs.rule_return, value: format.format(jobs.rule_return), color: palette.muted});
        rows.push({label: "Exact solution", score: jobs.exact_return, value: format.format(jobs.exact_return), color: palette.gold});
        drawResults(ctx, view, "Mean payoff on shifted boards", rows, jobs.exact_return, t);
      }, assign],
  ];
  return displays.map(([duration, title, description, draw, source = route]) => ({
    duration: duration * 1000, title, description, draw, source,
  }));
}

async function loadLesson() {
  const get = id => document.getElementById(id);
  const player = get("lesson-player");
  const description = get("lesson-description");
  try {
    const response = await fetch("lesson.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const {routing, assignment} = await response.json();
    const scenes = lesson(routing, assignment);
    const canvas = get("lesson-canvas");
    const ctx = canvas.getContext("2d");
    const board = get("lesson-board");
    const play = get("lesson-play");
    const back = get("lesson-back");
    const next = get("lesson-next");
    const title = get("lesson-title");
    const count = get("lesson-count");
    const progress = get("lesson-progress");
    const source = get("lesson-source");
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const starts = [0];
    for (const scene of scenes) starts.push(starts.at(-1) + scene.duration);
    progress.max = starts.at(-1);
    let slide = 0;
    let elapsed = 0;
    let running = false;
    let final = false;
    let animation;
    let previous;
    let view;

    function paint(phase) {
      ctx.setTransform(canvas.width / view.w, 0, 0, canvas.height / view.h, 0, 0);
      rect(ctx, 0, 0, view.w, view.h, palette.background);
      scenes[slide].draw(ctx, view, reducedMotion.matches ? 1 : phase);
    }

    function resize() {
      const width = board.clientWidth;
      const narrow = matchMedia("(max-width: 680px)").matches;
      view = {w: narrow ? 430 : 1060, h: narrow ? 480 : 410, narrow};
      const resolution = Math.min(devicePixelRatio, 2);
      canvas.width = Math.round(width * resolution);
      canvas.height = Math.round(board.clientHeight * resolution);
      paint(running ? elapsed / scenes[slide].duration : 1);
    }

    function announce() {
      const scene = scenes[slide];
      title.textContent = scene.title;
      description.textContent = scene.description;
      canvas.setAttribute("aria-label", `${scene.title}. ${scene.description}`);
      count.value = `${slide + 1} / ${scenes.length}`;
      back.disabled = slide === 0;
      next.disabled = slide === scenes.length - 1;
      source.href = scene.source;
      source.textContent = scene.source.includes("job_assignment") ? "Assignment benchmark" : "Routing benchmark";
    }

    function pause() {
      running = false;
      cancelAnimationFrame(animation);
      play.textContent = final ? "Replay" : "Play";
    }

    function tick(now) {
      if (!running) return;
      if (previous !== undefined) elapsed += now - previous;
      previous = now;
      while (elapsed >= scenes[slide].duration) {
        if (slide === scenes.length - 1) {
          final = true;
          progress.value = progress.max;
          paint(1);
          pause();
          return;
        }
        elapsed -= scenes[slide].duration;
        slide++;
        announce();
      }
      progress.value = starts[slide] + elapsed;
      paint(elapsed / scenes[slide].duration);
      animation = requestAnimationFrame(tick);
    }

    function select(index) {
      pause();
      slide = index;
      final = false;
      elapsed = 0;
      play.textContent = "Play";
      progress.value = starts[index];
      announce();
      paint(1);
    }

    play.addEventListener("click", () => {
      if (running) {
        pause();
        return;
      }
      if (final) select(0);
      previous = undefined;
      running = true;
      play.textContent = "Pause";
      animation = requestAnimationFrame(tick);
    });
    back.addEventListener("click", () => select(slide - 1));
    next.addEventListener("click", () => select(slide + 1));
    player.addEventListener("keydown", event => {
      if (event.key === "ArrowRight" && !next.disabled) {
        event.preventDefault();
        select(slide + 1);
      } else if (event.key === "ArrowLeft" && !back.disabled) {
        event.preventDefault();
        select(slide - 1);
      }
    });
    player.classList.add("ready");
    play.disabled = false;
    announce();
    resize();
    new ResizeObserver(resize).observe(board);
  } catch (error) {
    description.textContent = "The lesson could not load. The routing replay is available on its benchmark page.";
    console.error(error);
  }
}

loadLesson();
