//Gradient Descent and weights

fn grad_weight(x_train: Vec<f64>, y_train: Vec<f64>) -> f64 {
    let lr: f64 = 0.0005;
    let mut sum: f64 = 0.0;
    let mut w: f64 = 0.0;
    let mut gd: f64 = 0.0;
    let max_epoch: i32 = 11125000;
    let mut epoch: i32 = 0;


    let n = x_train.len();
    let n_len = n as f64;

    while epoch < max_epoch {
        sum = 0.0;

        for i in 0..n {
            gd = (-2.0 * x_train[i]) * (y_train[i] - (w * x_train[i]));
            sum += gd;
        }
        gd = sum / n_len;

        w = w - (lr * gd);

        //println!("gradient descent is {} for the epoch: {}", gd, epoch);

        epoch += 1;

    }

    w
}




use rand::seq::SliceRandom;
use rand::rng;

fn train_test_split(
    x: &Vec<f64>,
    y: &Vec<f64>,
    train_ratio: f64
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {

    let n = x.len();

    let mut indices: Vec<usize> = (0..n).collect();
    indices.shuffle(&mut rng());

    let train_size = (n as f64 * train_ratio) as usize;

    let mut x_train = Vec::new();
    let mut y_train = Vec::new();
    let mut x_test = Vec::new();
    let mut y_test = Vec::new();

    for (i, idx) in indices.iter().enumerate() {

        if i < train_size {
            x_train.push(x[*idx]);
            y_train.push(y[*idx]);
        } else {
            x_test.push(x[*idx]);
            y_test.push(y[*idx]);
        }
    }

    (x_train, y_train, x_test, y_test)
}


fn predict(w: f64, x: &Vec<f64>) -> Vec<f64> {
    let mut y_pred: Vec<f64> = Vec::new();
    for val in x {
        y_pred.push(w * val);
    }
    y_pred
}

fn mean_squared_loss(y_true: &Vec<f64>, y_pred: &Vec<f64>) -> f64 {
    let n = y_true.len() as f64;
    let mut sum: f64 = 0.0;

    for i in 0..y_true.len() {
        sum += (y_true[i] - y_pred[i]).powi(2);
    }
    sum/n
}

fn main() {
    let mut X: Vec<f64> = Vec::new();
    let mut Y: Vec<f64> = Vec::new();

    for a in 0..19 {
        let x = a as f64;
        X.push(x);
        let y = (2.0 * x) + 3.0;
        Y.push(y);
    }
    assert_eq!(X.len(), Y.len());
    // split data
    let (x_train, y_train, x_test, y_test) =
        train_test_split(&X, &Y, 0.8);

    // train model
    let w = grad_weight(x_train, y_train);

    // predict on test data
    let y_pred = predict(w, &x_test);

    // evaluate
    let loss = mean_squared_loss(&y_test, &y_pred);

    println!("Test loss: {}", loss);
}
