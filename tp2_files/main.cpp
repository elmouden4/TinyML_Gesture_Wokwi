#include <Arduino.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <math.h>

// ---- TFLite Micro (TensorFlowLite_ESP32) ----
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Modele personnel du TP1, converti avec xxd au TP2 : aucun modele fourni.
#include "model_data_25034860.h" // replace APOGEE as in the exported header

// ---- Wi-Fi Wokwi ----
static const char* WIFI_SSID = "Wokwi-GUEST";
static const char* WIFI_PASS = "";

// ---- MQTT ----
static const char* MQTT_HOST = "host.wokwi.internal";
static const uint16_t MQTT_PORT = 1883;
static const char* MQTT_TOPIC = "tinyml/tp2/25034860/acc";  // replace APOGEE with your ID

// ---- LEDs (class 0..3) ----
static const int LED0 = 23;
static const int LED1 = 21;
static const int LED2 = 19;
static const int LED3 = 18;

// ---- Model window: 64 samples, 3 axes ----
static constexpr int N = 64;
static constexpr int D = 3;
static constexpr int kFrameSize = N * D;  // 192

// Ring buffer for raw accel
static float ring_f[kFrameSize];
static int ring_idx = 0;       // next write position (0..63)
static bool window_full = false;
// Une fenetre de 64 points, puis une decision tous les 16 nouveaux points.
// A 50 Hz : 1,28 s de donnees ; pas de 0,32 s, chevauchement de 75 %.
static constexpr int STRIDE = 16;  // comparer 64, 32 et 16 dans le TP
static_assert(STRIDE == 16 || STRIDE == 32 || STRIDE == 64,
              "Use STRIDE 16, 32 or 64");
static constexpr float THRESHOLD = 0.60f; // same validation threshold as TP1
static float ready_window[kFrameSize];
static bool inference_pending = false;
static int grid_count = 0, rate_count = 0;
static double origin = 0, previous_t = -1, first_rate_t = 0, window_end = 0;
static float previous_xyz[3];
static uint32_t sequence = 0;
// Un seul lot recu : le callback le copie, loop() le traite avant le suivant.
static double pending_t[N];
static float pending_xyz[N][D];
static size_t pending_count = 0;

// ---- Quantization (read from model tensor params) ----
static float INPUT_SCALE = 1.0f;
static int INPUT_ZERO_POINT = 0;

// ---- TFLM globals ----
static tflite::AllOpsResolver resolver;
static const tflite::Model* model = nullptr;

static tflite::MicroErrorReporter micro_error_reporter;
static tflite::ErrorReporter* error_reporter = &micro_error_reporter;

static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input = nullptr;
static TfLiteTensor* output = nullptr;

// RAM reservee pour les tenseurs et structures de TFLite Micro, pas le modele.
// malloc reserve 60 KiB + marge d'alignement ; AllocateTensors organise l'arene.
// arena_used_bytes() indique l'occupation, pas la RAM totale du programme.
// Si AllocateTensors echoue : essayer 70 ou 80 KiB selon la RAM disponible.
static constexpr size_t kTensorArenaSize = 60 * 1024;
static uint8_t* tensor_arena = nullptr;

// MQTT
WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);

// ---------------- Helpers ----------------
static void setOneHotLED(int cls) {
  digitalWrite(LED0, (cls == 0) ? HIGH : LOW);
  digitalWrite(LED1, (cls == 1) ? HIGH : LOW);
  digitalWrite(LED2, (cls == 2) ? HIGH : LOW);
  digitalWrite(LED3, (cls == 3) ? HIGH : LOW);
}

static int argmax_tensor(const TfLiteTensor* out) {
  int best_i = 0;
  int n = out->dims->data[out->dims->size - 1];

  if (out->type == kTfLiteInt8) {
    int8_t best = out->data.int8[0];
    for (int i = 1; i < n; i++) {
      int8_t v = out->data.int8[i];
      if (v > best) { best = v; best_i = i; }
    }
    return best_i;
  }

  if (out->type == kTfLiteUInt8) {
    uint8_t best = out->data.uint8[0];
    for (int i = 1; i < n; i++) {
      uint8_t v = out->data.uint8[i];
      if (v > best) { best = v; best_i = i; }
    }
    return best_i;
  }

  float best = out->data.f[0];
  for (int i = 1; i < n; i++) {
    float v = out->data.f[i];
    if (v > best) { best = v; best_i = i; }
  }
  return best_i;
}

static int8_t quantize(float x) {
  int q = (int)lroundf(x / INPUT_SCALE + INPUT_ZERO_POINT);
  if (q < -128) q = -128;
  if (q > 127) q = 127;
  return (int8_t)q;
}

static void wifiConnect() {
  Serial.print("[WiFi] Connecting to ");
  Serial.println(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS, 6);

  while (WiFi.status() != WL_CONNECTED) {
    setOneHotLED(-1);
    delay(250);
    Serial.print(".");
  }
  Serial.println();
  Serial.print("[WiFi] OK IP=");
  Serial.println(WiFi.localIP());
}

static void mqttConnect() {
  mqttClient.setServer(MQTT_HOST, MQTT_PORT);

  while (!mqttClient.connected()) {
    String clientId = String("wokwi-") + String(MQTT_TOPIC) + "-" + String((uint32_t)ESP.getEfuseMac(), HEX);
    Serial.print("[MQTT] Connecting as ");
    Serial.println(clientId);

    if (mqttClient.connect(clientId.c_str())) {
      Serial.println("[MQTT] OK");
      if (mqttClient.subscribe(MQTT_TOPIC)) {
        Serial.print("[MQTT] Subscription requested: ");
        Serial.println(MQTT_TOPIC);
      } else Serial.println("[MQTT] Subscribe failed");
    } else {
      Serial.print("[MQTT] Failed rc=");
      Serial.println(mqttClient.state());
      setOneHotLED(-1);
      delay(1000);
    }
  }
}

static void tflmSetup() {
  // GetModel lit la structure du modele en Flash ; aucun entrainement ici.
  model = tflite::GetModel(gesture_model_int8_APOGEE_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("[TFLM] Schema version mismatch");
    while (true) delay(100);
  }

  // Allocate once; do not assume the ESP32 has PSRAM.
  uint8_t* storage = (uint8_t*)malloc(kTensorArenaSize + 15);
  tensor_arena = storage ? (uint8_t*)(((uintptr_t)storage + 15) & ~(uintptr_t)15) : nullptr;
  if (!tensor_arena) {
    Serial.println("[TFLM] ERROR: tensor_arena alloc failed");
    while (true) delay(100);
  }

  // Le resolver associe les operateurs du modele a leurs implementations.
  interpreter = new tflite::MicroInterpreter(
    model,
    resolver,
    tensor_arena,
    kTensorArenaSize,
    error_reporter,
    /*resource_vars=*/nullptr,
    /*profiler=*/nullptr
  );

  // Reservation des tenseurs une seule fois, avant de recevoir les mesures.
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[TFLM] AllocateTensors failed -> increase kTensorArenaSize (e.g. 70KB/80KB)");
    while (true) delay(100);
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  Serial.println("[TFLM] Model loaded");
  Serial.printf("[TFLM] Arena used=%u reserved=%u bytes\n", (unsigned)interpreter->arena_used_bytes(), (unsigned)kTensorArenaSize);
  Serial.print("[TFLM] Input type="); Serial.println(input->type);
  Serial.print("[TFLM] Input bytes="); Serial.println(input->bytes);
  Serial.print("[TFLM] Output type="); Serial.println(output->type);

  // Must match TP requirement: int8 model
  if (input->type != kTfLiteInt8) {
    Serial.println("[TFLM] ERROR: expected int8 input model");
    while (true) delay(100);
  }
  if (input->dims->size != 3 || input->dims->data[0] != 1 ||
      input->dims->data[1] != N || input->dims->data[2] != D ||
      input->bytes != kFrameSize || output->type != kTfLiteInt8 ||
      output->dims->size != 2 || output->dims->data[0] != 1 ||
      output->dims->data[1] != 4 || output->bytes != 4 ||
      !isfinite(input->params.scale) || !isfinite(output->params.scale) ||
      input->params.scale <= 0 || output->params.scale <= 0) {
    Serial.println("[TFLM] ERROR: expected INT8 [1,64,3] -> [1,4], positive scales");
    while (true) delay(100);
  }

  INPUT_SCALE = input->params.scale;
  INPUT_ZERO_POINT = input->params.zero_point;

  Serial.print("[TFLM] Input scale="); Serial.println(INPUT_SCALE, 8);
  Serial.print("[TFLM] Input zero_point="); Serial.println(INPUT_ZERO_POINT);
}

// Receive SI units; make a regular 50 Hz grid before windowing.
static void reset_window() {
  ring_idx = grid_count = rate_count = 0;
  window_full = inference_pending = false;
  previous_t = -1;
  setOneHotLED(-1);
}

static void push_grid(const float* si, double t, bool rate_ok) {
  // Tampon circulaire : ecraser le plus ancien point, conserver les 64 derniers.
  for (int a = 0; a < D; ++a) ring_f[ring_idx * D + a] = si[a] / 9.80665f;
  ring_idx = (ring_idx + 1) % N;
  ++grid_count;
  if (grid_count >= N) window_full = true;
  if (window_full && rate_ok && (grid_count - N) % STRIDE == 0) {
    for (int i = 0; i < N; ++i)
      for (int a = 0; a < D; ++a)
        ready_window[i * D + a] = ring_f[((ring_idx + i) % N) * D + a];
    window_end = t;
    inference_pending = true;
  }
}

static void push_sample(double t, const float* si) {
  // Temps capteur en secondes : cadence reelle, puis interpolation a 50 Hz.
  if (previous_t >= 0 && t <= previous_t) return; // duplicate/out-of-order
  if (previous_t >= 0 && t - previous_t > .08 + 1e-9) reset_window();
  if (previous_t < 0) {
    origin = first_rate_t = previous_t = t;
    rate_count = 1;
    for (int a = 0; a < D; ++a) previous_xyz[a] = si[a];
    push_grid(si, t, false);
    return;
  }
  ++rate_count;
  double hz = (rate_count - 1) / (t - first_rate_t);
  bool rate_ok = rate_count >= 50 && hz >= 45 && hz <= 55;
  if (rate_count >= 50 && !rate_ok) {
    Serial.printf("[RATE] %.2f Hz outside 45--55: restart capture at 50 Hz\n", hz);
    reset_window();
    return;
  }
  double next_t = origin + grid_count / 50.0;
  while (next_t <= t + 1e-9) {
    float u = (next_t - previous_t) / (t - previous_t);
    u = fminf(1, fmaxf(0, u));
    float point[3];
    for (int a = 0; a < D; ++a) point[a] = previous_xyz[a] + u * (si[a] - previous_xyz[a]);
    push_grid(point, next_t, rate_ok);
    next_t = origin + grid_count / 50.0;
  }
  previous_t = t;
  for (int a = 0; a < D; ++a) previous_xyz[a] = si[a];
}

static void run_inference_if_ready() {
  if (!inference_pending) return;
  inference_pending = false;
  float mean[D] = {0, 0, 0};
  for (int i = 0; i < N; ++i)
    for (int a = 0; a < D; ++a) mean[a] += ready_window[i * D + a] / N;
  int saturated = 0;
  for (int i = 0; i < N; ++i) {
    for (int a = 0; a < D; ++a) {
      // TP1: center each axis, clip to [-4,4] g; NO standard deviation.
      float x = fminf(4, fmaxf(-4, ready_window[i * D + a] - mean[a]));
      float u = x / INPUT_SCALE + INPUT_ZERO_POINT;
      saturated += u < -128 || u > 127;
      input->data.int8[i * D + a] = quantize(x);
    }
  }
  // Invoke execute le modele sur le tenseur INT8 prepare ci-dessus.
  // Le chronometrage exclut reception, pretraitement et quantification.
  uint32_t start = micros();
  TfLiteStatus status = interpreter->Invoke();
  uint32_t elapsed = micros() - start;
  if (status != kTfLiteOk) { setOneHotLED(-1); Serial.println("[TFLM] Invoke failed"); return; }
  int cls = argmax_tensor(output);
  float scores[4];
  for (int c = 0; c < 4; ++c)
    scores[c] = output->params.scale * (output->data.int8[c] - output->params.zero_point);
  int decision = scores[cls] >= THRESHOLD ? cls : -1;
  setOneHotLED(decision);
  StaticJsonDocument<512> result;
  result["seq"] = sequence++;
  result["start"] = window_end - 63.0 / 50;
  result["end"] = window_end;
  result["class_raw"] = cls;
  result["decision"] = decision;
  result["invoke_us"] = elapsed;
  result["saturation"] = saturated / float(kFrameSize);
  JsonArray values = result.createNestedArray("scores");
  for (float score : scores) values.add(score);
  char message[512];
  serializeJson(result, message, sizeof(message));
  Serial.print("[PRED] "); Serial.println(message);
}

static void process_pending_samples() {
  const size_t count = pending_count;
  pending_count = 0;
  for (size_t i = 0; i < count; ++i) {
    push_sample(pending_t[i], pending_xyz[i]);
    // Traiter chaque fenetre avant que les mesures suivantes la remplacent.
    run_inference_if_ready();
  }
}

static void mqttCallback(char* topic, byte* payload, unsigned int length) {
  // Reception/validation uniquement ; Invoke est appele ensuite dans loop().
  pending_count = 0;
  static StaticJsonDocument<8192> doc;
  if (length > 7000 || deserializeJson(doc, payload, length)) {
    Serial.println("[RX] Invalid JSON/oversized packet"); reset_window(); return;
  }
  const char* keys[] = {"t", "x", "y", "z"};
  bool arrays = doc["t"].is<JsonArray>();
  size_t count = arrays ? doc["t"].size() : 1;
  if (!count || count > 64) { reset_window(); return; }
  // Validate the complete batch before accepting any of its samples.
  for (const char* key : keys) {
    if (arrays && (!doc[key].is<JsonArray>() || doc[key].size() != count)) { reset_window(); return; }
    for (size_t i = 0; i < count; ++i) {
      JsonVariant value = arrays ? doc[key][i].as<JsonVariant>() : doc[key].as<JsonVariant>();
      if (!value.is<double>() || !isfinite(value.as<double>())) { reset_window(); return; }
    }
  }
  for (size_t i = 0; i < count; ++i) {
    pending_t[i] = arrays ? doc["t"][i].as<double>() : doc["t"].as<double>();
    for (int a = 0; a < D; ++a)
      pending_xyz[i][a] = arrays ? doc[keys[a + 1]][i].as<float>() : doc[keys[a + 1]].as<float>();
  }
  pending_count = count;
}

// ---------------- Arduino entry points ----------------
void setup() {
  Serial.begin(115200);

  pinMode(LED0, OUTPUT);
  pinMode(LED1, OUTPUT);
  pinMode(LED2, OUTPUT);
  pinMode(LED3, OUTPUT);
  setOneHotLED(-1);

  Serial.println("[SYS] Booting...");

  tflmSetup();
  wifiConnect();

  // Le buffer MQTT contient un message complet, pas seulement une mesure.
  if (!mqttClient.setBufferSize(8192)) {
    Serial.println("[MQTT] ERROR: message buffer allocation failed");
    while (true) delay(100);
  }
  mqttClient.setCallback(mqttCallback);
  mqttConnect();

  Serial.print("[SYS] Ready, waiting MQTT JSON on: ");
  Serial.println(MQTT_TOPIC);
}

void loop() {
  if (!mqttClient.connected()) mqttConnect();
  mqttClient.loop();
  process_pending_samples();
}
