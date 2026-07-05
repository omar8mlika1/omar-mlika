#define TRIG_PIN 9
#define ECHO_PIN 10
#define BUZZER_PIN 13

long duration;
float distance;

void setup() {
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  pinMode(BUZZER_PIN, OUTPUT);

  Serial.begin(9600);
}

void loop() {
  // Envoi impulsion ultrason
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  // Lecture de l'écho
  duration = pulseIn(ECHO_PIN, HIGH);

  // Calcul distance (cm)
  distance = duration * 0.034 / 2;

  Serial.print("Distance: ");
  Serial.print(distance);
  Serial.println(" cm");

  // Condition buzzer
  if (distance < 5 && distance > 0) {
    digitalWrite(BUZZER_PIN, HIGH);  // buzzer ON
  } else {
    digitalWrite(BUZZER_PIN, LOW);   // buzzer OFF
  }

  delay(200);
}
