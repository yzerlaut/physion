"""
optogenetic stimulation

methods of physion.analysis.read_NWB.Data (see the Data class)
"""
import numpy as np
from physion.analysis import tools


class OptoMixin:

    def has_opto(self):
        return ('OptogeneticSeries' in self.nwbfile.stimulus)

    def build_opto(self,
        specific_time_sampling=None,
        interpolation='linear',
        verbose=True):

        if self.has_opto():

            self.opto = self.nwbfile.stimulus['OptogeneticSeries'].data[:]

            self.t_opto = tools.build_timestamps(\
                        self.nwbfile.stimulus, 'OptogeneticSeries')

            if verbose:
                print(' [ok] --> "opto" built successfully ')

            if specific_time_sampling is not None:
                return tools.resample(self.t_opto,
                                    self.opto,
                                    specific_time_sampling,
                                    interpolation=interpolation,
                                    verbose=verbose)
        else:
            print(' %s --> "opto" not available ...' % self.df_name)

    def opto_periods(self):
        """
        (start, stop) times of the periods where the opto is on
            (the digital signal of the LED is > 0), computed once per data file
            -> (t_on, t_off) arrays
        """
        if getattr(self, '_opto_periods', None) is None:
            self.build_opto(verbose=False)
            on = (np.asarray(self.opto).flatten()>0).astype(int)
            t = np.asarray(self.t_opto).flatten()
            # 0->1 and 1->0 transitions (opto on at the start / at the end included)
            changes = np.diff(np.concatenate([[0], on, [0]]))
            istart, istop = np.flatnonzero(changes==1), np.flatnonzero(changes==-1)
            self._opto_periods = (t[istart], t[np.clip(istop, 0, len(t)-1)])
        return self._opto_periods
