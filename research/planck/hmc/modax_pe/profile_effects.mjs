// Standalone postprocessing. The sampler and solver do not depend on Node.
import { readFileSync } from "node:fs";
import { join } from "node:path";

const names = ["omega_b", "omega_c", "h", "tau", "ln1e10As", "ns"];
const runs = [
  ["band200", "ABCMB-disco-sample-27.csv"],
  ["weighted164", "ABCMB-weighted164-sample-27.csv"],
  ["combined164", "ABCMB-v222-combined-T4-split-HMC-27.csv"],
  ["hydrogen", "ABCMB-v226-kinetic-T4-split-HMC-27.csv"],
];
const count = 32;
const kept = 288;

function check(ok, message) {
  if (!ok) throw new Error(message);
}

const mean = x => x.reduce((s, v) => s + v, 0) / x.length;
const diff = (x, y) => x.map((v, i) => v - y[i]);

function covariance(x, y) {
  const a = mean(x), b = mean(y);
  return x.reduce((s, v, i) => s + (v - a) * (y[i] - b), 0) / (x.length - 1);
}

function chainMeans(x) {
  const sums = Array(count).fill(0);
  x.forEach((v, i) => { sums[i % count] += v; });
  return sums.map(v => v / kept);
}

function readDraws(csv, record) {
  // The project exports a plain header and one row of unquoted numbers per draw.
  const lines = csv.trim().split(/\r?\n/);
  const header = lines.shift().split(",");
  const keys = Object.keys(record.parameters);
  check(header.slice(0, 3).join() === "chain,round,accepted" &&
        header.slice(11).join() === keys.join() && keys.length === 27 &&
        keys.slice(0, 6).join() === names.join(), "Invalid CSV columns");
  check(lines.length === count * kept, "Expected exactly 9,216 retained positions");
  const rows = lines.map((line, i) => {
    const cells = line.split(",");
    const row = cells.map(Number);
    check(row.length === header.length && row[0] === i % count + 1 &&
          row[1] === 97 + Math.floor(i / count) && [0, 1].includes(row[2]) &&
          cells.slice(11).every(v => v.trim() !== "") &&
          row.slice(11).every(Number.isFinite), "Invalid draw " + i);
    return row;
  });
  const averages = {};
  keys.forEach((key, j) => {
    const x = rows.map(row => row[11 + j]);
    const saved = record.parameters[key];
    check(Math.abs(mean(x) - saved.mean) < 1e-8 * saved.sd &&
          Math.abs(Math.sqrt(covariance(x, x)) / saved.sd - 1) < 1e-8,
          "Wrong run or parameter column for " + key);
    if (j < 6) averages[key] = chainMeans(x);
  });
  return { averages, accepted: rows.map(row => row[2]) };
}

function compare(x, y, scale) {
  const delta = diff(y, x);
  const error = Math.sqrt(covariance(delta, delta) / count);
  check(error > 0 && scale > 0, "Degenerate paired contrast");
  return {
    shift_in_bank_sd: mean(delta) / scale,
    se_in_bank_sd: error / scale,
    paired_t: mean(delta) / error,
    chain_correlation: covariance(x, y) / Math.sqrt(covariance(x, x) * covariance(y, y)),
  };
}

function analyze(records, panels, csv) {
  const [optics, growth, thermal, resolution] = panels;
  check(records.length === 5 && records.every(r =>
    r.seed === 728391 && r.chains === count && r.rounds === 384 && r.discard === 96 &&
    r.pilot_sha256 === records[0].pilot_sha256 && r.response_sha256 === records[0].response_sha256
  ), "Only compare the matched split runs");
  check(panels.every(r => r.positions === 1152) && resolution.rounds === 36 &&
        [optics, growth, thermal].every(r => r.rounds.length === 36 &&
        r.rounds.every((v, i) => v === 97 + i * 8)) &&
        [growth, thermal].every(r => r.input_sha256 === optics.input_sha256 &&
        r.stream_sha256 === optics.stream_sha256), "Mismatched replay inputs");
  const grid = optics.runs[3];
  const steps = growth.runs[0];
  const reference = resolution.comparisons;
  const sky = thermal.comparisons;
  const abc = sky.kvaerno3_to_tight.parameters;
  const hydro = sky.hydrogen_to_tight.parameters;
  const contrasts = [
    grid.paired.nominal200_to_weighted164.score.shifts,
    steps.paired.weighted164_to_combined164.score.shifts,
    sky.kvaerno3_to_hydrogen.parameters,
  ];
  const draws = csv.map((body, i) => readDraws(body, records[i + 1]));
  const paired = {};
  for (const [a, b] of [[0, 1], [1, 2], [2, 3], [0, 2]]) {
    const x = draws[a], y = draws[b];
    const parameters = {};
    for (const k of names) {
      const d = compare(x.averages[k], y.averages[k], abc[k].sd);
      if (a + 1 === b) {
        d.replay = contrasts[a][k].shift_in_sd;
        d.replay_mcse = contrasts[a][k].mcse_in_sd;
      }
      parameters[k] = d;
    }
    paired[runs[a][0] + "_to_" + runs[b][0]] = {
      different_decisions: diff(x.accepted, y.accepted).filter(Boolean).length,
      parameters,
    };
  }
  const device = {};
  const conditional = growth.reference.cost;
  for (const [tag, method] of Object.entries(steps.methods)) {
    const evolution = method.ode_s - conditional.ode_s;
    const projection = method.projection_with_score_s - conditional.projection_with_score_s;
    const gap = method.total_s - conditional.total_s;
    check(Math.abs(evolution + projection - gap) < 1e-10 && gap > 0, "Stage totals disagree");
    device[tag] = {
      stage_ratio: method.total_s / conditional.total_s,
      evolution_gap_s: evolution,
      optical_gap_s: projection,
      evolution_share: evolution / gap,
    };
  }
  const resolution_effects = {};
  for (const k of names) {
    const base = reference.base_to_tight.shifts[k];
    const checkA = reference.weighted164_to_tight.shifts[k].shift_in_sd;
    const checkB = grid.methods.weighted164.vs_class.shifts[k].shift_in_sd;
    check(Math.abs(checkA - checkB) < 1e-12 && abc[k].sd === hydro[k].sd,
          "Inconsistent scale or resolution anchor");
    const effects = { tight_minus_base: base.shift_in_sd, mcse: base.mcse_in_sd };
    for (const [tag, index, replay] of [["combined164", 3, abc], ["hydrogen", 4, hydro]]) {
      const original = records[index].class_contrast[k];
      const observed = original.difference / replay[k].sd;
      const excess = -replay[k].shift_in_sd;
      effects[tag] = {
        chain_minus_base: observed,
        chain_mcse: original.pooled_mcse / replay[k].sd,
        model_minus_tight: excess,
        replay_mcse: replay[k].mcse_in_sd,
        remainder: observed - base.shift_in_sd - excess,
      };
    }
    resolution_effects[k] = effects;
  }
  return { input_sha256: optics.input_sha256, device, paired, resolution_effects };
}

const folder = process.argv[2];
check(folder, "Pass the directory containing the four extracted CSVs");
const load = name => JSON.parse(readFileSync(new URL(name + ".json", import.meta.url), "utf8"));
const result = analyze(
  load("combined-chains"),
  ["optics-t4", "growth-t4", "thermal-sky-t4", "optical-resolution"].map(load),
  runs.map(([, file]) => readFileSync(join(folder, file), "utf8")),
);
console.log(JSON.stringify(result, null, 2));
