import numpy as np
import math
import cv2
from numpy._core.umath import NAN
import numpy.typing as npt
from numpy.fft import fft, fftshift, ifft, ifft2, ifftshift
from PIL import Image, ImageShow
import scipy 
import argparse


def rotate(image: np.ndarray, angle: float) -> npt.NDArray:
    D, H = image.shape

    print("Shape: " + str(D) + ", " + str(H))

    # rot_image = np.ndarray((D, D), dtype=image.dtype)

    center = (D / 2, D / 2)
    scale = 1.0

    # We vragen rotatiematrix op voor een bepaalde angle
    M = cv2.getRotationMatrix2D(center, angle, scale)

    rotated = cv2.warpAffine(image, M, (D, D))
    return rotated


def generate_sinogram(image: np.ndarray, num_angles) -> npt.NDArray:
    # Gebruikt om de hoogte van het sinogram te definieren en hoeveel "sensors" er gebruikt worden
    # p_max = 100
    # p_min = -100

    # We moeten een padded image maken zodat de hoeken niet afgecut worden
    H, W = image.shape;
    D = math.ceil(math.hypot(H, W))

    # We maken de padded images met dimensies DxD en fullen het met nullen
    padded = np.zeros((D, D), dtype=np.float64) 

    # We berekenen hier de startcoordinaten
    y0 = (D - H) // 2
    x0 = (D - W) // 2

    # We stoppen dan onze bestaande image in de padding
    padded[y0:y0 + H, x0:x0+W] = image

    # Dan houden we nog rekening met dat we maar tot 180 graden gaan (daarna zijn samples redundant)
    # Ok, dit gaan we nimeer gebruiken aangezien we hoeken gebruiken voor indexering
    # angle_size = 180.0 // num_angles

    # We definieren een halfopen bereik van 0 tot 180 graden
    # TODO: Opzoeken wat linspace precies genereerd
    angles = np.linspace(0.0, 180.0, num_angles, endpoint=False)


    # We initializeren hier het sinogram
    # We gaan er even van uit dat we een sensor voor elke pixel rij hebben (wat logisch is want we willen door elke pixel een straal trekken)
    sinogram = np.zeros((D, num_angles), dtype=np.float64)

    for m, theta in enumerate(angles):
        rotated = rotate(padded, -theta)

        # Lees alle projecties  af op de x-as
        sinogram[:, m] = rotated.sum(axis=0)
        # sinogram[m, :] = rotated.sum(axis=0)

    return sinogram

def FBP(sinogram: np.ndarray, max_angle_deg=360.0, pixcount=None, distPerPix=None):
    N, M = sinogram.shape
    pixcount = pixcount or M
    distPerPix = distPerPix or 2.0 / pixcount
    detCount = M

    # noise van streaks verminderen
    upsampled = upsample_angles(sinogram, 3)

    filtered = filtersino(upsampled, detCount, distPerPix)
    bpj = backprojection(filtered, upsampled.shape[0], detCount, distPerPix, max_angle_deg)
    return bpj

def filtersino(sinogram: np.ndarray,nDet:int, pixdist:float):
    #Image.fromarray(np.real(sinogram)).show()
    inc = np.ceil(np.log2(2 * nDet))
    padding = int(2 ** inc)
    # print("inc", inc, "pad", padding)

    # fft voor elke y 

    f = np.fft.fftfreq(padding, d=pixdist)
    # Hamming window, maakt de filter wat zachter
    ramp = np.abs(f) * (0.54 + 0.46 * np.cos(np.pi * f / (0.5 / pixdist)))
    #ramp = np.abs(np.fft.fftfreq(padding, d=pixdist))
    balance = np.fft.fft(sinogram, padding, axis=1)

    # Image.fromarray(np.real(ramp)).show()
    # Image.fromarray(np.real(balance)).show()


    res = np.real(np.fft.ifft(balance * ramp, axis=1))
    trim = res[:, :nDet]

    return trim

def backprojection(sinogram: np.ndarray, numAngles:int, pixcount: int, pixdist: float, max_angle = 360.0):
    span = np.deg2rad(max_angle)
    angles = np.linspace(0, span, numAngles, endpoint=False)
    # spacing between angles
    dTheta = span / numAngles
    print("theta: ", dTheta, "numAngles: ", numAngles)

    # MxM image
    coords = (np.arange(pixcount) - (pixcount - 1) / 2.0) * pixdist 
    x, y = np.meshgrid(coords, coords)


    # detector bin positions, zelfde spacing als the pixels
    numDet = sinogram.shape[1]
    detectors = ((np.arange(numDet) - (numDet - 1) / 2.0) - 0.5) * pixdist

    # moet numDet zijn of er gaat wa mis
    image = np.zeros((pixcount, pixcount))
    #image = np.zeros((numDet, numDet))

    for a, theta in enumerate(angles):
    #     tx = x * np.cos(theta)
    #     ty = y * np.sin(theta)
    #     t = tx + ty
        t = x * np.cos(theta) - y * np.sin(theta)
        interp = np.interp(t.ravel(), detectors, sinogram[a], left=0, right=0)
        image += interp.reshape(pixcount, pixcount)

    # values zijn x2 als ge rond gaat
    if np.isclose(max_angle, 360.0):
        dTheta *= 0.5
    elif max_angle > 180.0:
        raise ValueError("max angle moet 180 of 360 zijn")

    return image * dTheta

# duplicate & extrapolate om nog wa samples te maken, het undersampled rn
# generated
def upsample_angles(sino, k):
    if k == 1: return sino
    out = []
    ext = np.vstack([sino, sino[0][::-1]])
    for i in range(len(sino) * k):
        p = i / k
        i0 = int(p)
        w = p - int(p)
        out.append((1 - w) * ext[i0] + w * ext[i0 + 1])
    return np.array(out)



def CTSlice(sinogram: np.ndarray, max_angle = 360.0):
    N, M = sinogram.shape
    G_t = fftshift(fft(ifftshift(sinogram, axes=0),  axis=0), axes=0) # 1D-fft langs de p-as, elke colom apart
# Wanneer het element in een lus gelijk is aan 180 graden. Moeten we de naar de 0-colom gaan en de frequentie spiegelen. In plaats van hier een check op uit te voeren kunnen we op de laatste colom gewoon een nieuwe colom met de de gespiegelde waarden van de 0-de colom bevat invoegen

    # TODO:
    # G[M, 0:N] = G[0, N:0]

    G = []

    if max_angle == 180:
        firstCol = G_t[:, 0]

        # G_t += firstCol

        G = np.column_stack((G_t, firstCol[::-1]))

    else:
        G = G_t
    
    # G = fft(ifftshift(sinogram, axes=0),  axis=0) # 1D-fft langs de p-as, elke colom apart


    
    #ImageShow.show(Image.fromarray(np.real(G)))

    spec2D = np.zeros((N, N), dtype=np.complex128)


    for u in range(N):
        for v in range(N):
            # We moeten van -N/2 naar N/2 werken natuurlijk
            nu = u - N/2
            nv = v - N/2
            # r = math.sqrt(u * u + v * v) # eerst berekenen we de radius
            r = math.sqrt(nu ** 2 + nv ** 2) # eerst berekenen we de radius
            # phi = math.atan2(u, v) # We berekenen de hoek die we gaan gebruiken om te bepalen welke frequentie de waarde echt is
            # phi = math.atan2(nu, nv) * 180 / math.pi # We berekenen de hoek die we gaan gebruiken om te bepalen welke frequentie de waarde echt is, is dit in radians want dan moeten we nog wat zaken aanpassen zodat het de hoek toont
            # BELANGRIJKS: atan2 verwacht eerst de verticale component en dan de horizontale
            # Daarnaast maakt dit waarden van -180 - +180 en niet van 0 - 360 waardoor we de plooi logica een beetje moeten aanpassen
            phi = math.atan2(nv, nu) * 180 / math.pi # We berekenen de hoek die we gaan gebruiken om te bepalen welke frequentie de waarde echt is, is dit in radians want dan moeten we nog wat zaken aanpassen zodat het de hoek toont


            f = r
            theta = phi 

            if max_angle == 180:
                if(phi < 0):
                    # Naar binnen vouwen
                    # Opgelet: we zijn hier al onder  nul dus  -180 klopt niet
                    theta = 0
                    f = -r
                elif phi >= 180:
                    theta = phi - 180
                    f = -r
                else:
                    theta = phi
                    f = r

            
            # We moeten hier eerst nog omzetten van (f, theta) naar (k_float, m_float) indices in de G-array aangezien de G-array van +f-max naar -f-max gaat.

            # We moeten dan eigenlijk gaan checken wat de hoogste frequentie is zodat we weten hoe groet 1 index verschil is en dan onze f delen door die max * het aantal elementen (stappen)
            # Hetzelfde voor de hoek
            k = f + N/2
            # M is het aantal hoeken
            m = theta * (M / max_angle)

            # if m == max_angle:
            #     m = 0

            # We slagen elk punt waar r >= N over zodat we binnen de correcte range blijven
            if r >= N/2:
                continue

            # Interpolate from G om complex nummer te vinden
            # BELANGRIJK: Moduli mogen hier niet gedaan  worden tenzij het een 360° sinogram is. Want anders gaan we niet rond.
            k0 = math.floor(k)
            k1 = (k0 + 1)

            # Check of de K groter is en we aan de rand zitten en skip in dat geval
            if k >= N - 1 or k < 0:
                continue

            m0 = math.floor(m)
            m1 = (m0 + 1)

            # Als we bezig zijn met een 360° sinogram dan kunnen we gewoon aansluiten aan 0 maar dit gaat niet voor een 180° sinogram
            if max_angle == 360 and m1 == M:
                m1 = 0

            # Vind alle afstanden tot het berekende punt naar alle omliggende punten
            # dP1 = math.sqrt((p1[0] - theta)**2 + (p1[1] - f)**2)
            # dP2 = math.sqrt((p2[0] - theta)**2 + (p2[1] - f)**2)
            # dP3 = math.sqrt((p3[0] - theta)**2 + (p3[1] - f)**2)
            # dP4 = math.sqrt((p4[0] - theta)**2 + (p4[1] - f)**2)

            # Vind alle values van de punten nog checken of deze oproep wel effectief klopt
            # print("p1: ", p1)
            # print("NxM: ", N , "x" , M)
            # print("(theta, f): ", theta , "," , f)
            # print("(k, m): ", k , "," , m)
            # vP1 = G[p1[0], p1[1]]
            # vP2 = G[p2[0], p2[1]]
            # vP3 = G[p3[0], p3[1]]
            # vP4 = G[p4[0], p4[1]]
            # vP1 = G[np.clip(p1[1], minF, maxF), p1[0]]
            # vP2 = G[np.clip(p2[1], minF, maxF), p1[0]]
            # vP3 = G[np.clip(p3[1], minF, maxF), p1[0]]
            # vP4 = G[np.clip(p4[1], minF, maxF), p1[0]]
            # vP1 = G[np.clip(k0, minF, maxF), np.clip(m0, minT, maxT)]
            # vP2 = G[np.clip(k1, minF, maxF), np.clip(m0, minT, maxT)]
            # vP3 = G[np.clip(k0, minF, maxF), np.clip(m1, minT, maxT)]
            # vP4 = G[np.clip(k1, minF, maxF), np.clip(m1, minT, maxT)]


            #print("k0: ", k0, " k1: ", k1)
            vP1 = G[k0, m0]
            vP2 = G[k1, m0]
            vP3 = G[k0, m1]
            vP4 = G[k1, m1]

            alpha = k - k0
            beta = m - m0

            w00 = (1 - alpha)*(1 - beta)
            w10 = alpha * (1 - beta)
            w01 = (1 - alpha) * beta
            w11 = alpha * beta

            # Interpolate en vind de waarde op die plek
            # TODO: Fix interpolatie
            # value = (vP1 * dP1 + vP2 * dP2 + dP3 * vP3 + dP4 * vP4) / (vP1 + vP2 + vP3 + vP4)
            value = w00 * vP1 + w10 * vP2 + w01 * vP3 + w11 * vP4


            # print("val: " , value)

            # Omgekeerde dimenties want eerste array is van alle rijen en de tweede van de cols
            spec2D[v, u] = value

    return spec2D



def main(args):
    img = []

    if args.input != "":
        img = Image.open(args.input)
    else:
        img = Image.open("Data/Parallel Projection/SheppLoganPhantom.png")
    # img = Image.open("Data/Parallel Projection/Lotus.png")
    # img = Image.open("Data/test3.png")

    img_ar = np.array(img)
    # img_ar = np.ndarray(img)

    num_angles = 1000

    # if args.angles != None:
    #     num_angles = args.angles


    # TODO: Eigen sinogram generatie nog fixen, klopt nog niet helemaal precies
    # sinogram = generate_sinogram(img_ar, num_angles)

    # sin_im = Image.fromarray(sinogram)
    # sin_im = Image.fromarray(img)

    # ImageShow.show(sin_im)
    # img.show()

    img = Image.open(args.input).convert("L")
    sinogram = np.asarray(img, dtype=float)
    # sinogram = np.zeros((img.size[1], img.size[0]), dtype=float) 
    # sinogram[0:img.size[1], 0:img.size[0]] = img

    ## BELANGRIJK: Dit hier hangt ervan af of de colommmen of rijen de hoek voorstellen
    sinogramT = sinogram.T

    # print(img.size)

    max_angle = 360 if args.angles == None else int(args.angles)

    print(max_angle)

    img_bp = FBP(sinogram, max_angle)
    ImageShow.show(Image.fromarray(np.real(img_bp)))

    # TODO: Deze functie deftig schrijven
    # F_cart = CTSlice(sinogram, 180)

    F_cart = CTSlice(sinogramT, max_angle)

    # imfft = to_polar_coords(np.ndarray())
    #
    # imfft_im = Image.fromarray(np.log1p(np.abs(F_cart)))
    imfft_im = Image.fromarray(np.real(np.abs(F_cart)))

    #ImageShow.show(imfft_im)

    # image = np.real(fftshift(ifft2(ifftshift(imfft))))
    # image = np.real(fftshift(ifft2(ifftshift(imfft))))
    # image = np.real(fftshift(ifft2(ifftshift(F_cart))))
    image = fftshift(ifft2(ifftshift(F_cart)))

    # print("F_cart:", F_cart.dtype, "NaNs:", np.isnan(F_cart).sum(), "min/max:", np.nanmin(np.abs(F_cart)), np.nanmax(np.abs(F_cart)))
    # print("image: ", image.dtype,  "NaNs:", np.isnan(image).sum(),  "min/max:", np.nanmin(image), np.nanmax(image))


    image_arr = Image.fromarray(np.interp(np.real(image), (np.real(image).min(), np.real(image).max()), (0.0, 255.0)).astype(np.uint8))
    ImageShow.show(image_arr)

    # reverse = inverse_fourier_slice(sinogram, num_angles)
    #
    # reverse_real = np.real(reverse)
    #
    #
    #
    # reverse_im = Image.fromarray(reverse_real)
    #
    # ImageShow.show(reverse_im)

def tmpmain(args):
    img = []

    if args.input != "":
        img = Image.open(args.input)
    else:
        img = Image.open("Data/Parallel Projection/SheppLoganPhantom.png")
    img_ar = np.array(img)

    num_angles = 1000

    # crashte bij rgb/a
    img = Image.open(args.input).convert("L")
    sinogram = np.asarray(img, dtype=float)
    # sinogram = np.zeros((img.size[1], img.size[0]), dtype=float) 
    # sinogram[0:img.size[1], 0:img.size[0]] = img

    max_angle = args.angles or 360
    max_angle = 360 if args.angles == None else int(args.angles)

    print(max_angle)

    img_bp = FBP(sinogram, max_angle)

    ImageShow.show(Image.fromarray(np.real(img_bp)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process image parameters")
    parser.add_argument("input", help="input file name")
    parser.add_argument("-a", "--angles", help="sinogram angle size")
    parser.add_argument("-s", "--sinogram-generation", help="Indicate if sinogram still needs to be generated for this image")

    args = parser.parse_args()
    #tmpmain(args)
    main(args)


