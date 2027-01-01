#ifndef MAIN_H
#define MAIN_H

#include <Arduino.h>
#include <FastLED.h>

/**
 * Interrupt handlers for encoders
 */
void left_interrupt();
void right_interrupt();

/**
 * Setup and main loop
 */
void setup();
void loop();

/**
 * Command processing and parsing
 */
void processCommand(String command);

/**
 * Motor control
 */
void setMotorsPWM(int leftA, int leftB, int rightA, int rightB);

/**
 * Odometry and speed calculation
 */
void updateOdometry();
void computeSpeed();
void computeWheelsPID();
void shutdownSystem();
void blinkLedStripOnStartup();
bool initIna226();
bool findIna226();
void updateIna226();
bool readIna226Register(uint8_t reg, uint16_t* value);
bool writeIna226Register(uint8_t reg, uint16_t value);
void scanI2cBus();
void printIna226Debug();
bool parseSetLed(const String& command, int* brightness, String* colorName);
bool parseColorName(const String& name, CRGB* color);
void resetPID();
void setRobotVelocity(float linearVelocity, float angularVelocity);
#endif // MAIN_H
