#include <Arduino.h>

const int LEDS[] = {23, 21, 19, 18};
const int NLEDS = 4;

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("LED TEST START");

  for (int i = 0; i < NLEDS; i++) {
    pinMode(LEDS[i], OUTPUT);
    digitalWrite(LEDS[i], LOW);
  }
}

void loop() {
  for (int i = 0; i < NLEDS; i++) {
    Serial.print("LED ");
    Serial.print(i);
    Serial.println(" ON");

    digitalWrite(LEDS[i], HIGH);
    delay(500);

    Serial.print("LED ");
    Serial.print(i);
    Serial.println(" OFF");

    digitalWrite(LEDS[i], LOW);
  }
}
