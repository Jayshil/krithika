###############################################################
#######                                                 #######
#######           P L O T   C O S M E T I C S           #######
#######                                                 #######
###############################################################
from matplotlib import rcParams, font_manager
from pylab import rc

def _font_families(preferred=('Arial', 'Helvetica Neue', 'Helvetica', 'Liberation Sans')):
    """The preferred sans-serif families that are installed, then DejaVu Sans.

    Actual family names (not the generic ``'sans-serif'``) keep every text in
    this font after a styled plot function has restored the rcParams; only
    installed ones, since matplotlib warns about every missing family.
    """
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in preferred if f in have] + ['DejaVu Sans']    


rcParams['figure.figsize'] = [16/1.5, 9/1.5]

rcParams['axes.linewidth'] = 0.7
rcParams['axes.labelsize'] = 16
rcParams['axes.titlepad'] = 8
rcParams['axes.titlesize'] = 18

rcParams['font.family'] = _font_families()
rcParams['mathtext.fontset'] = 'stixsans'

rcParams['lines.linewidth'] = 2.

rcParams['image.cmap'] = 'plasma'

rcParams['xtick.direction'] = 'in'
rcParams['ytick.direction'] = 'in'
rcParams['xtick.labelsize']= 14
rcParams['ytick.labelsize']= 14

rcParams['font.size'] = 14.

rcParams['xtick.major.width'] = 0.7
rcParams['xtick.major.size'] = 7
rcParams['xtick.major.pad']='7'

rcParams['xtick.minor.visible']=True
rcParams['xtick.minor.width'] = 0.5
rcParams['xtick.minor.size'] = 3.5

rcParams['ytick.major.width'] = 0.7
rcParams['ytick.major.size'] = 7
rcParams['ytick.major.pad']='7'

rcParams['ytick.minor.visible']=True
rcParams['ytick.minor.width'] = 0.5
rcParams['ytick.minor.size'] = 3.5


rcParams['legend.frameon']= False
rcParams['legend.fontsize'] = 14

rcParams['mathtext.default'] = 'regular' 

rcParams['savefig.dpi'] = 300
rcParams['figure.dpi'] = 100

###############################################################