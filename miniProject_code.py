import io
import tkinter as tk
from PIL import Image, ImageOps
import numpy as np
import tensorflow as tf
from tkinter import ttk

# Load or train the MNIST model
def load_mnist_model():
    try:
        model = tf.keras.models.load_model('mnist_cnn.h5')
    except:
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        x_train = x_train / 255.0
        x_test = x_test / 255.0
        x_train = x_train.reshape(-1, 28, 28, 1)
        x_test = x_test.reshape(-1, 28, 28, 1)
        y_train = tf.keras.utils.to_categorical(y_train, 10)
        y_test = tf.keras.utils.to_categorical(y_test, 10)

        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
            tf.keras.layers.MaxPooling2D((2,2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(100, activation='relu'),
            tf.keras.layers.Dense(10, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        model.fit(x_train, y_train, epochs=2, validation_data=(x_test, y_test))
        model.save('mnist_cnn.h5')
    return model

model = load_mnist_model()

class InkCalcApp:
    def __init__(self, root):
        self.root = root
        self.root.title("InkCalc: Handwritten Calculator")

        self.canvas = tk.Canvas(root, width=200, height=200, bg='white', cursor='cross')
        self.canvas.pack()

        self.instruction_label = tk.Label(root, font=('Arial', 16))
        self.instruction_label.pack()

        # Operation selection
        self.operation_var = tk.StringVar(root)
        self.operation_var.set('+')  # default

        operation_frame = tk.Frame(root)
        operation_frame.pack(pady=5)

        tk.Label(operation_frame, text="Select Operation: ", font=('Arial', 14)).pack(side=tk.LEFT)
        operations_menu = tk.OptionMenu(operation_frame, self.operation_var, '+', '-', '*', '/')
        operations_menu.config(font=('Arial', 14))
        operations_menu.pack(side=tk.LEFT)

        self.result_label = tk.Label(root, font=('Arial', 24))
        self.result_label.pack()

        btn_frame = tk.Frame(root)
        btn_frame.pack()

        self.recognize_btn = tk.Button(btn_frame, text="Recognize Digit", command=self.recognize_digit)
        self.recognize_btn.pack(side=tk.LEFT, padx=5)

        tk.Button(btn_frame, text="Clear Canvas", command=self.clear_canvas).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Reset All", command=self.reset_all).pack(side=tk.LEFT, padx=5)

        self.old_x = None
        self.old_y = None
        self.canvas.bind('<B1-Motion>', self.paint)
        self.canvas.bind('<ButtonRelease-1>', self.reset)

        # State variables
        self.digits = []
        self.update_instruction()

    def update_instruction(self):
        if len(self.digits) == 0:
            self.instruction_label.config(text="Draw the FIRST digit and click 'Recognize Digit'")
        elif len(self.digits) == 1:
            self.instruction_label.config(text="Draw the SECOND digit and click 'Recognize Digit'")
        else:
            result_text = self.calculate_result()
            self.instruction_label.config(text=f"Result of {self.digits[0]} {self.operation_var.get()} {self.digits[1]} = {result_text}. Click 'Reset All' to start over")

    def paint(self, event):
        if self.old_x and self.old_y:
            self.canvas.create_line(self.old_x, self.old_y, event.x, event.y,
                                    width=10, fill='black', capstyle=tk.ROUND, smooth=True)
        self.old_x = event.x
        self.old_y = event.y

    def reset(self, event):
        self.old_x, self.old_y = None, None

    def clear_canvas(self):
        self.canvas.delete('all')

    def recognize_digit(self):
        # Grab canvas image as postscript and convert to PIL Image
        ps = self.canvas.postscript(colormode='mono')
        img = Image.open(io.BytesIO(ps.encode('utf-8'))).convert('L')
        img = ImageOps.invert(img)
        img = img.resize((28, 28))
        img = np.array(img) / 255.0
        img = img.reshape(1, 28, 28, 1)
        pred = model.predict(img)
        digit = np.argmax(pred)

        self.digits.append(digit)
        self.result_label.config(text=f"Recognized Digit: {digit}")
        self.clear_canvas()
        self.update_instruction()

        if len(self.digits) == 2:
            result_text = self.calculate_result()
            self.result_label.config(text=f"Result: {result_text}")
            self.recognize_btn.config(state=tk.DISABLED)

    def calculate_result(self):
        a, b = self.digits
        op = self.operation_var.get()
        try:
            if op == '+':
                return a + b
            elif op == '-':
                return a - b
            elif op == '*':
                return a * b
            elif op == '/':
                return round(a / b, 3) if b != 0 else 'Error (div by 0)'
        except Exception as e:
            return f'Error: {e}'

    def reset_all(self):
        self.digits = []
        self.result_label.config(text='')
        self.clear_canvas()
        self.recognize_btn.config(state=tk.NORMAL)
        self.update_instruction()

if __name__ == "__main__":
    root = tk.Tk()
    app = InkCalcApp(root)
    root.mainloop()
