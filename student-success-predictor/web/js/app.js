let model = null;
let norm = null;

const sliders = [
  ["hours", "v-hours"],
  ["att", "v-att"],
  ["prev", "v-prev"],
  ["sleep", "v-sleep"],
  ["hw", "v-hw"],
];

sliders.forEach(([id, outId]) => {
  const input = document.getElementById(id);
  const out = document.getElementById(outId);
  input.addEventListener("input", () => { out.textContent = input.value; });
});

async function initModel() {
  const btn = document.getElementById("predict-btn");
  try {
    const [weightsRes, normRes] = await Promise.all([
      fetch("./model/weights.json"),
      fetch("./model/norm_params.json"),
    ]);
    if (!weightsRes.ok || !normRes.ok) throw new Error("Не удалось загрузить JSON модели");

    const weights = await weightsRes.json();
    norm = await normRes.json();

    model = tf.sequential();
    model.add(tf.layers.dense({ inputShape: [5], units: 32, activation: "elu" }));
    model.add(tf.layers.dense({ units: 16, activation: "elu" }));
    model.add(tf.layers.dense({ units: 1, activation: "linear" }));

    weights.forEach((w, idx) => {
      const kernel = tf.tensor(w.kernel);
      const bias = tf.tensor(w.bias);
      model.layers[idx].setWeights([kernel, bias]);
      kernel.dispose();
      bias.dispose();
    });

    btn.disabled = false;
    btn.textContent = "Спрогнозувати бал";
  } catch (err) {
    console.error(err);
    btn.textContent = "Помилка завантаження моделі (запустіть через сервер)";
  }
}

document.getElementById("predict-btn").addEventListener("click", () => {
  if (!model || !norm) return;

  const raw = ["hours", "att", "prev", "sleep", "hw"].map((id) =>
    parseFloat(document.getElementById(id).value)
  );
  const scaled = raw.map((val, i) => (val - norm.mean[i]) / norm.std[i]);

  const inputTensor = tf.tensor2d([scaled]);
  const prediction = model.predict(inputTensor);
  const score = Math.max(0, Math.min(100, prediction.dataSync()[0]));

  inputTensor.dispose();
  prediction.dispose();

  const resEl = document.getElementById("result");
  resEl.style.display = "block";
  resEl.className = score >= 80 ? "good" : score >= 60 ? "mid" : "low";
  resEl.textContent = `Прогнозований бал: ${score.toFixed(1)} / 100`;
});

initModel();
