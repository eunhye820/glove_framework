/*
 * SMA 글러브 4채널 제어 펌웨어
 * sma_glove_pkg (Python)과 1:1로 맞춰진 프로토콜 사용
 *
 * ── 하드웨어 핀 ──────────────────────────────────────────
 *  채널  | SMA PWM 출력 | 포텐셔미터 입력
 *   0    |    D3        |    A0   (Finger1 = 엄지)
 *   1    |    D5        |    A1   (Finger2 = 검지)
 *   2    |    D6        |    A2   (Finger3 = 중지)
 *   3    |    D9        |    A3   (Finger4&5 = 약지+소지)
 *
 * ── 시리얼 프로토콜 (115200 baud) ───────────────────────
 *  PC → Arduino : "S<ch> <angle_deg>\n"      예) "S0 45.0\n"
 *  Arduino → PC : "<ms> | Finger1 sp:X ang:Y pwm:Z | Finger2 ...\n"
 *
 * ── 시리얼 모니터 직접 테스트 ────────────────────────────
 *  "S0 30"  → 채널0(엄지) 목표각도 30도
 *  "S1 60"  → 채널1(검지) 목표각도 60도
 *  "S 0"    → 전체 목표각도 0도 (전부 정지)
 *
 * ── 포텐셔미터 미연결 시 ────────────────────────────────
 *  SIMULATE_SENSOR를 1로 두면 센서 없이도 ang가 서서히 setpoint에
 *  수렴하는 것처럼 시뮬레이션합니다.
 */

#define SIMULATE_SENSOR 1   // 포텐셔미터 없으면 1, 있으면 0

const int NUM_CH = 4;
const char* CH_NAMES[NUM_CH] = {"Finger1", "Finger2", "Finger3", "Finger4&5"};

const int PWM_PINS[NUM_CH]    = {3, 5, 6, 9};
const int SENSOR_PINS[NUM_CH] = {A0, A1, A2, A3};

// SMA는 가열(수축)만 제어, 냉각은 자연복원
// 따라서 error > 0 일 때만 PWM 출력
float Kp = 3.0;   // 비례 게인 (조인트별로 다르게 할 경우 배열로 변경)

float setpoint[NUM_CH];  // 목표각도 (deg)
float angle[NUM_CH];     // 현재각도 (deg)  — 센서 or 시뮬레이션
int   pwm_out[NUM_CH];

// 시뮬레이션용: 1차 지연으로 setpoint 추종
#if SIMULATE_SENSOR
float sim_angle[NUM_CH];
const float SIM_TAU = 0.3;   // 시정수(초), 작을수록 빠르게 추종
#endif

const unsigned long CTRL_PERIOD = 20;   // 50 Hz
const unsigned long SEND_PERIOD = 33;   // ~30 Hz

unsigned long last_ctrl = 0;
unsigned long last_send = 0;

// ── 센서 읽기 ───────────────────────────────────────────
float read_angle(int ch) {
#if SIMULATE_SENSOR
  return sim_angle[ch];
#else
  // 포텐셔미터: 0~1023 → 0~90 deg (범위는 실제 기구에 맞게 조정)
  int raw = analogRead(SENSOR_PINS[ch]);
  return (float)raw * 90.0f / 1023.0f;
#endif
}

// ── P 제어 → PWM ────────────────────────────────────────
void control_loop() {
  for (int i = 0; i < NUM_CH; i++) {
    float err = setpoint[i] - angle[i];
    // SMA는 수축만 → error > 0 일 때만 통전
    float out = (err > 0) ? Kp * err : 0.0f;
    pwm_out[i] = (int)constrain(out * 255.0f / 90.0f, 0, 255);
    analogWrite(PWM_PINS[i], pwm_out[i]);
  }
}

// ── 시뮬레이션 업데이트 ──────────────────────────────────
#if SIMULATE_SENSOR
void update_sim(float dt) {
  for (int i = 0; i < NUM_CH; i++) {
    // 1차 지연: 가열 시 추종, 냉각(복원) 시도 자연 감쇄
    if (setpoint[i] > sim_angle[i]) {
      sim_angle[i] += (setpoint[i] - sim_angle[i]) * (dt / SIM_TAU);
    } else {
      // 복원은 더 느리게 (SMA 냉각 특성)
      sim_angle[i] += (setpoint[i] - sim_angle[i]) * (dt / (SIM_TAU * 3));
    }
  }
}
#endif

// ── 시리얼 파싱 ─────────────────────────────────────────
void parse_command(String line) {
  line.trim();
  if (line.length() == 0) return;

  // "S<ch> <angle>" — 단일 채널
  if (line.charAt(0) == 'S') {
    int sp = line.indexOf(' ');
    if (sp < 0) return;

    String ch_str = line.substring(1, sp);

    // "S 0" — 전체 초기화
    if (ch_str.trim() == "" || ch_str.trim() == " ") {
      for (int i = 0; i < NUM_CH; i++) setpoint[i] = 0.0f;
      Serial.println("# 전체 채널 0도로 초기화");
      return;
    }

    int ch = ch_str.toInt();
    if (ch < 0 || ch >= NUM_CH) {
      Serial.print("# 오류: 채널 범위 초과 (0~");
      Serial.print(NUM_CH - 1);
      Serial.println(")");
      return;
    }
    float ang = line.substring(sp + 1).toFloat();
    ang = constrain(ang, 0.0f, 90.0f);
    setpoint[ch] = ang;
    return;
  }
}

// ── 상태 전송 ────────────────────────────────────────────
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

// ── setup / loop ─────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  for (int i = 0; i < NUM_CH; i++) {
    setpoint[i]  = 0.0f;
    angle[i]     = 0.0f;
    pwm_out[i]   = 0;
    pinMode(PWM_PINS[i], OUTPUT);
    analogWrite(PWM_PINS[i], 0);
#if SIMULATE_SENSOR
    sim_angle[i] = 0.0f;
#endif
  }
  Serial.println("# SMA 글러브 4채널 펌웨어 준비됨");
  Serial.println("# 명령: S<채널0~3> <각도0~90>   예) S0 45");
  Serial.println("# 전체정지: S 0");
}

void loop() {
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    parse_command(line);
  }

  unsigned long now = millis();

  if (now - last_ctrl >= CTRL_PERIOD) {
    float dt = (now - last_ctrl) / 1000.0f;
    last_ctrl = now;

#if SIMULATE_SENSOR
    update_sim(dt);
#endif
    for (int i = 0; i < NUM_CH; i++) {
      angle[i] = read_angle(i);
    }
    control_loop();
  }

  if (now - last_send >= SEND_PERIOD) {
    last_send = now;
    send_state();
  }
}
