/*
 * SMA 글러브 4채널 제어 펌웨어 (sma_glove_4channel)
 *
 * 시리얼 프로토콜 (sma_glove_pkg/serial_link.py와 동일):
 *   PC → Arduino : "S<ch> <angle_deg>\n"   (채널 0~3, 목표각도)
 *   Arduino → PC : "<millis> | Finger1 sp:X ang:Y pwm:Z | Finger2 ... | Finger3 ... | Finger4&5 ...\n"
 *
 * 하드웨어:
 *   - 채널당 SMA 와이어 + 포지션 센서(포텐셔미터)
 *   - PWM 출력으로 전류 → SMA 수축 제어
 */

const int NUM_CH = 4;
const char* CH_NAMES[NUM_CH] = {"Finger1", "Finger2", "Finger3", "Finger4&5"};

// 포텐셔미터 (각도 피드백)
const int SENSOR_PINS[NUM_CH] = {A0, A1, A2, A3};

// PWM 출력 (SMA 가열 전류)
const int PWM_PINS[NUM_CH]    = {3, 5, 6, 9};

// PD 게인
float Kp[NUM_CH] = {2.0, 2.0, 2.0, 2.0};
float Kd[NUM_CH] = {0.1, 0.1, 0.1, 0.1};

float setpoint[NUM_CH];      // 목표 각도 (deg)
float angle[NUM_CH];         // 현재 각도 (deg)
float prev_error[NUM_CH];
int   pwm_out[NUM_CH];

const int CTRL_HZ       = 50;
const int CTRL_PERIOD   = 1000 / CTRL_HZ;
const int SEND_PERIOD   = 33;   // ~30 Hz 출력

unsigned long last_ctrl = 0;
unsigned long last_send = 0;

// 포텐셔미터 ADC → 각도 (0~90 deg 범위로 매핑, 하드웨어에 맞게 조정)
float read_angle(int ch) {
  int raw = analogRead(SENSOR_PINS[ch]);
  return (float)raw / 1023.0f * 90.0f;
}

void pd_control() {
  float dt = (float)CTRL_PERIOD / 1000.0f;
  for (int i = 0; i < NUM_CH; i++) {
    float err   = setpoint[i] - angle[i];
    float d_err = (err - prev_error[i]) / dt;
    float out   = Kp[i] * err + Kd[i] * d_err;
    prev_error[i] = err;

    // 수축 방향만 PWM (SMA는 가열로 수축, 냉각은 자연 복원)
    int pwm = (int)constrain(out * 255.0f / 90.0f, 0, 255);
    analogWrite(PWM_PINS[i], pwm);
    pwm_out[i] = pwm;
  }
}

void parse_command(String line) {
  // "S<ch> <angle>"
  if (line.charAt(0) != 'S') return;
  int sp = line.indexOf(' ');
  if (sp < 0) return;
  int ch = line.substring(1, sp).toInt();
  if (ch < 0 || ch >= NUM_CH) return;
  setpoint[ch] = line.substring(sp + 1).toFloat();
}

void send_state() {
  Serial.print(millis());
  for (int i = 0; i < NUM_CH; i++) {
    Serial.print(" | ");
    Serial.print(CH_NAMES[i]);
    Serial.print(" sp:");
    Serial.print(setpoint[i], 1);
    Serial.print(" ang:");
    Serial.print(angle[i], 1);
    Serial.print(" pwm:");
    Serial.print(pwm_out[i]);
  }
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < NUM_CH; i++) {
    setpoint[i]    = 0.0;
    prev_error[i]  = 0.0;
    pinMode(PWM_PINS[i], OUTPUT);
  }
}

void loop() {
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    parse_command(line);
  }

  unsigned long now = millis();

  if (now - last_ctrl >= CTRL_PERIOD) {
    last_ctrl = now;
    for (int i = 0; i < NUM_CH; i++) {
      angle[i] = read_angle(i);
    }
    pd_control();
  }

  if (now - last_send >= SEND_PERIOD) {
    last_send = now;
    send_state();
  }
}
