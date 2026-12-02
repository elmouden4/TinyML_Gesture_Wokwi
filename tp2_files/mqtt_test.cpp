#include <Arduino.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>

// ---- Wi-Fi Wokwi ----
static const char* WIFI_SSID = "Wokwi-GUEST";
static const char* WIFI_PASS = "";

// ---- MQTT ----
static const char* MQTT_HOST = "test.mosquitto.org";
static const uint16_t MQTT_PORT = 1883;

// IMPORTANT: replace APOGEE with your ID (same as phyphox + python)
static const char* MQTT_TOPIC = "tinyml/tp2/APOGEE/acc";

WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);

static void wifiConnect() {
  Serial.print("[WiFi] Connecting to ");
  Serial.println(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS, 6);

  while (WiFi.status() != WL_CONNECTED) {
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
      if (!mqttClient.subscribe(MQTT_TOPIC)) Serial.println("[MQTT] Subscribe failed");
      Serial.print("[MQTT] Subscription requested: ");
      Serial.println(MQTT_TOPIC);
    } else {
      Serial.print("[MQTT] Failed rc=");
      Serial.println(mqttClient.state());
      delay(1000);
    }
  }
}

static void mqttCallback(char* topic, byte* payload, unsigned int length) {
  // Log raw payload (so you can confirm MQTT reception)
  Serial.print("[RX] topic=");
  Serial.print(topic);
  Serial.print(" | payload=");
  for (unsigned int i = 0; i < length; i++) Serial.print((char)payload[i]);
  Serial.println();

  static StaticJsonDocument<8192> doc;
  if (deserializeJson(doc, payload, length)) { Serial.println("[RX] Invalid JSON"); return; }
  Serial.print("[RX] samples=");
  Serial.println(doc["t"].is<JsonArray>() ? doc["t"].size() : 1);
  Serial.println("[RX] t/x/y/z received; verify the same topic in phyphox and Python.");

}

void setup() {
  Serial.begin(115200);
  delay(200);

  Serial.println("[SYS] MQTT logger (no TFLM) starting...");
  Serial.print("[SYS] Topic: ");
  Serial.println(MQTT_TOPIC);

  wifiConnect();

  mqttClient.setBufferSize(8192);
  mqttClient.setCallback(mqttCallback);
  mqttConnect();

  Serial.println("[SYS] Ready: waiting for MQTT/JSON accel samples");
}

void loop() {
  if (!mqttClient.connected()) mqttConnect();
  mqttClient.loop();
}
