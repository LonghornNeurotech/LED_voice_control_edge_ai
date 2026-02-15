import os
import time

class LEDController:
    def __init__(self):
        # Using the ACT LED (Green) - Active Low (0=ON, 1=OFF)
        self.led_root = "/sys/class/leds/ACT"
        self.brightness_path = f"{self.led_root}/brightness"
        self.trigger_path = f"{self.led_root}/trigger"
        self.max_brightness_path = f"{self.led_root}/max_brightness"
        self.off_value = "1" # Default OFF (since inverted)

        if os.path.exists(self.brightness_path):
            print(f"LED Controller initialized at: {self.led_root} (Active Low)")
            
            # Read max brightness for OFF state
            if os.path.exists(self.max_brightness_path):
                try:
                    with open(self.max_brightness_path, 'r') as f:
                        self.off_value = f.read().strip()
                except:
                    pass

            # Disable trigger
            try:
                with open(self.trigger_path, 'w') as f:
                    f.write('none')
            except Exception as e:
                print(f"Could not disable LED trigger: {e}")
            
            # Start OFF
            self.turn_off()
        else:
            print("Internal LED path not found!")
            self.brightness_path = None

    def turn_on(self):
        if self.brightness_path:
            try:
                # INVERTED: 0 turns ON
                with open(self.brightness_path, 'w') as f:
                    f.write("0") 
            except Exception as e:
                print(f"Failed to turn LED ON: {e}")

    def turn_off(self):
        if self.brightness_path:
            try:
                # INVERTED: Max brightness turns OFF
                with open(self.brightness_path, 'w') as f:
                    f.write(self.off_value)
            except Exception as e:
                print(f"Failed to turn LED OFF: {e}")

    def cleanup(self):
        # Restore default trigger
        if self.trigger_path:
            try:
                with open(self.trigger_path, 'w') as f:
                    f.write('mmc0') 
            except:
                pass