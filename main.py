from get_info import get_info


def main():
    drug_name = input("Enter the drug name: ")
    info = get_info(drug_name)
    if info:
        print(f"Information for {drug_name}:\n{info}")
    else:
        print(f"No information found for {drug_name}.")

if __name__ == "__main__":
    main()