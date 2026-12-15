/*
 * EcoBin Smart-Bin Hardware Display & LED Controller (M5Stack Fire V2.6)
 *
 * Receives classification decisions from the laptop EcoBin app over USB-C Serial
 * (CH9102 @ 115200 baud) and shows colour-coded feedback on:
 *   - 2.0" 320x240 IPS display (Green = ACCEPT, Red = REFUSE, Yellow = UNCERTAIN)
 *   - 10 M5GO base side RGB LEDs (GPIO 15, if Adafruit_NeoPixel library is installed)
 *   - Built-in speaker tone on ACCEPT / REFUSE
 *   - Front buttons BtnA / BtnB / BtnC to switch Bin Mode on the laptop
 *
 * Arduino IDE 2.x setup:
 *   Board: M5Fire (or M5Stack-FIRE)
 *   Port:  COM10 (USB-Enhanced-SERIAL CH9102)
 *   Libraries: M5Unified (required), Adafruit NeoPixel (optional, for 10 side LEDs)
 */

#include <M5Unified.h>

#if __has_include(<Adafruit_NeoPixel.h>)
  #include <Adafruit_NeoPixel.h>
  #define ECOBIN_HAS_NEOPIXEL 1
  constexpr int kLedPin = 15;     // M5Stack Fire M5GO base RGB LED bar (GPIO 15)
  constexpr int kLedCount = 10;   // 5 LEDs on left + 5 LEDs on right
  Adafruit_NeoPixel strip(kLedCount, kLedPin, NEO_GRB + NEO_KHZ800);
#else
  #define ECOBIN_HAS_NEOPIXEL 0
#endif

// Remember active bin mode so pressing the same button toggles back to "sort".
String currentMode = "sort";

void setSideLeds(uint8_t r, uint8_t g, uint8_t b) {
#if ECOBIN_HAS_NEOPIXEL
  for (int i = 0; i < kLedCount; i++) {
    strip.setPixelColor(i, strip.Color(r, g, b));
  }
  strip.show();
#else
  (void)r; (void)g; (void)b;
#endif
}

void drawStatusScreen(uint32_t bgColor, uint32_t textColor,
                      const String& title, const String& itemClass,
                      const String& confPct, const String& binText) {
  M5.Display.fillScreen(bgColor);
  M5.Display.setTextColor(textColor, bgColor);

  M5.Display.setTextSize(3);
  M5.Display.setCursor(16, 22);
  M5.Display.println(title);

  M5.Display.drawFastHLine(16, 62, 288, textColor);

  M5.Display.setTextSize(2);
  M5.Display.setCursor(16, 82);
  M5.Display.printf("Item: %s (%s%%)\n", itemClass.c_str(), confPct.c_str());

  M5.Display.setCursor(16, 120);
  M5.Display.println("Target Bin:");
  M5.Display.setCursor(16, 146);
  M5.Display.println(binText);

  M5.Display.drawFastHLine(16, 196, 288, textColor);
  M5.Display.setTextSize(1);
  M5.Display.setCursor(16, 208);
  M5.Display.printf("Mode: %s\n", currentMode.c_str());
  M5.Display.setCursor(16, 222);
  M5.Display.print("BtnA: Paper   BtnB: Containers   BtnC: General");
}

void handleSerialLine(String line) {
  line.trim();
  if (line.length() == 0) return;

  // Format: DECISION|itemClass|confPct|binText
  int p1 = line.indexOf('|');
  int p2 = (p1 >= 0) ? line.indexOf('|', p1 + 1) : -1;
  int p3 = (p2 >= 0) ? line.indexOf('|', p2 + 1) : -1;

  String decision = (p1 > 0) ? line.substring(0, p1) : line;
  String item     = (p1 >= 0 && p2 > p1) ? line.substring(p1 + 1, p2) : "-";
  String conf     = (p2 >= 0 && p3 > p2) ? line.substring(p2 + 1, p3) : "0";
  String binText  = (p3 >= 0) ? line.substring(p3 + 1) : "";

  decision.toUpperCase();

  if (decision == "ACCEPT") {
    setSideLeds(0, 180, 40);  // Green
    drawStatusScreen(TFT_DARKGREEN, TFT_WHITE, "ACCEPTED", item, conf, binText);
    M5.Speaker.tone(1200, 110);
  } else if (decision == "REFUSE") {
    setSideLeds(220, 0, 0);   // Red
    drawStatusScreen(TFT_RED, TFT_WHITE, "REFUSED", item, conf, binText);
    M5.Speaker.tone(380, 240);
  } else if (decision == "UNCERTAIN") {
    setSideLeds(220, 160, 0); // Amber / Yellow
    drawStatusScreen(TFT_YELLOW, TFT_BLACK, "UNCERTAIN", item, conf, binText);
  } else {
    setSideLeds(0, 60, 180);  // Blue idle
    drawStatusScreen(TFT_NAVY, TFT_WHITE, "ECOBIN READY", item, conf, binText);
  }
}

void sendBinMode(const String& chosen) {
  currentMode = (currentMode == chosen) ? "sort" : chosen;
  Serial.print("BIN:");
  Serial.println(currentMode);
  setSideLeds(0, 60, 180);
  drawStatusScreen(TFT_NAVY, TFT_WHITE, "MODE UPDATED", "-", "0", currentMode);
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  M5.Display.setRotation(1);

#if ECOBIN_HAS_NEOPIXEL
  strip.begin();
  strip.setBrightness(60);
#endif

  setSideLeds(0, 60, 180);
  drawStatusScreen(TFT_NAVY, TFT_WHITE, "ECOBIN READY", "-", "0", "Waiting for laptop...");
}

void loop() {
  M5.update();

  if (M5.BtnA.wasPressed()) sendBinMode("paper_bin");
  if (M5.BtnB.wasPressed()) sendBinMode("containers_bin");
  if (M5.BtnC.wasPressed()) sendBinMode("general_waste");

  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    handleSerialLine(line);
  }

  delay(10);
}
