import struct
from tqdm import tqdm


def main():
    n_data = 100000000
    D = 96
    root = '/ssd4_data/deep/'

    # out
    with open(root + 'base.100M.fbin', 'wb') as ouf:
        # header
        ouf.write(
            struct.pack('<ii', n_data, D)
        )

        # input
        with open(root + 'base.1B.fbin', 'rb') as f:
            # skip
            f.read(8)
            for _ in tqdm(range(n_data)):
                ouf.write(f.read(D * 4))

        #
        print('done')


if __name__ == '__main__':
    main()
