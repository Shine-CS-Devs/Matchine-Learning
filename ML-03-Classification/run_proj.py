import load_data
import plot_data
import preprocess
import decision_tree
import fine_tune
import dt_test


def main():
    steps = [load_data, plot_data, preprocess, decision_tree, fine_tune, dt_test]
    for number, step in enumerate(steps, 1):
        print("\n===== STEP %d : %s =====" % (number, step.__name__))
        step.main()


if __name__ == "__main__":
    main()
