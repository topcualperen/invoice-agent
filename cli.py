
from agent import query_agent


def main():
    print("\n" + "=" * 55)
    print("  📄 Türkçe E-Fatura Analiz Agent'ı — Etkileşimli Mod")
    print("=" * 55)
    print("Çıkmak için 'q' veya 'çıkış' yazın.\n")

    while True:
        try:
            question = input("Sorunuz: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGüle güle!")
            break

        if not question:
            continue

        if question.lower() in ("q", "çıkış", "exit", "quit"):
            print("Güle güle!")
            break

        print("\nDüşünüyor...\n")
        answer = query_agent(question)
        print(f"Cevap:\n{answer}\n")
        print("-" * 50)


if __name__ == "__main__":
    main()